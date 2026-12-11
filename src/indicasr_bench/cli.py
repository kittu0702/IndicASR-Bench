"""Command line entry point.

  indicasr-bench transcribe --model openai/whisper-small --languages telugu hindi tamil --limit 100 --snr clean 10 5
  indicasr-bench score runs/transcripts.jsonl --judge --out runs/scored.jsonl
  indicasr-bench report runs/scored.jsonl --out results/report.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .report import aggregate, disagreement_examples, load_jsonl, score_rows, to_markdown


def _snr(v: str):
    return None if v.lower() == "clean" else float(v)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="indicasr-bench")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("transcribe", help="run an ASR model on FLEURS")
    t.add_argument("--model", required=True)
    t.add_argument("--languages", nargs="+", default=["telugu", "hindi", "tamil"])
    t.add_argument("--limit", type=int, default=100)
    t.add_argument("--snr", nargs="+", type=_snr, default=[None], help="'clean' and/or SNR values in dB")
    t.add_argument("--out", type=Path, default=Path("runs/transcripts.jsonl"))

    s = sub.add_parser("score", help="add WER/CER and optional LLM-judge scores")
    s.add_argument("transcripts", type=Path)
    s.add_argument("--judge", action="store_true", help="call the LLM judge (needs JUDGE_* env vars)")
    s.add_argument("--cache", type=Path, default=Path("runs/judge_cache.jsonl"))
    s.add_argument("--out", type=Path, default=Path("runs/scored.jsonl"))

    r = sub.add_parser("report", help="aggregate scored rows into a markdown report")
    r.add_argument("scored", type=Path)
    r.add_argument("--out", type=Path, default=Path("results/report.md"))

    a = p.parse_args(argv)
    if a.cmd == "transcribe":
        from .transcribe import transcribe

        transcribe(a.model, a.languages, a.out, limit=a.limit, snr_levels=a.snr)
        print(f"wrote {a.out}")
    elif a.cmd == "score":
        judge = None
        if a.judge:
            from .judge import Judge, openai_compatible_chat

            judge = Judge(openai_compatible_chat(), cache_path=a.cache)
        rows = score_rows(load_jsonl(a.transcripts), judge)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
        print(f"scored {len(rows)} rows -> {a.out}")
    else:
        rows = load_jsonl(a.scored)
        md = "# IndicASR-Bench report\n\n" + to_markdown(aggregate(rows))
        if any("intent_score" in x for x in rows):
            md += "\n" + disagreement_examples(rows)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
