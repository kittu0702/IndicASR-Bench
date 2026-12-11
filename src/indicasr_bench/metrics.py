"""Lexical ASR metrics (WER / CER) implemented from scratch.

No external dependencies: a plain Levenshtein alignment over tokens, which also
returns the substitution / deletion / insertion breakdown used in error analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence


@dataclass(frozen=True)
class EditCounts:
    substitutions: int
    deletions: int
    insertions: int
    reference_length: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        if self.reference_length == 0:
            return 0.0 if self.errors == 0 else 1.0
        return self.errors / self.reference_length

    def __add__(self, other: "EditCounts") -> "EditCounts":
        return EditCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.reference_length + other.reference_length,
        )


def edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> EditCounts:
    """Minimum edit alignment between two token sequences.

    Among alignments of equal cost, substitutions are preferred, then deletions,
    then insertions.
    """
    n, m = len(reference), len(hypothesis)
    # Each cell holds (cost, subs, dels, ins) for reference[:i] vs hypothesis[:j].
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                cur.append(prev[j - 1])
                continue
            c, s, d, ins = prev[j - 1]
            best = (c + 1, s + 1, d, ins)
            c, s, d, ins = prev[j]
            if c + 1 < best[0]:
                best = (c + 1, s, d + 1, ins)
            c, s, d, ins = cur[j - 1]
            if c + 1 < best[0]:
                best = (c + 1, s, d, ins + 1)
            cur.append(best)
        prev = cur
    _, s, d, ins = prev[m]
    return EditCounts(s, d, ins, n)


def word_tokens(text: str) -> List[str]:
    return text.split()


def char_tokens(text: str) -> List[str]:
    # Spaces are ignored so word-boundary differences are not double counted.
    return [c for c in text if not c.isspace()]


def wer(reference: str, hypothesis: str) -> float:
    return edit_counts(word_tokens(reference), word_tokens(hypothesis)).rate


def cer(reference: str, hypothesis: str) -> float:
    return edit_counts(char_tokens(reference), char_tokens(hypothesis)).rate


def corpus_wer(references: Iterable[str], hypotheses: Iterable[str]) -> EditCounts:
    total = EditCounts(0, 0, 0, 0)
    for r, h in zip(references, hypotheses):
        total = total + edit_counts(word_tokens(r), word_tokens(h))
    return total


def corpus_cer(references: Iterable[str], hypotheses: Iterable[str]) -> EditCounts:
    total = EditCounts(0, 0, 0, 0)
    for r, h in zip(references, hypotheses):
        total = total + edit_counts(char_tokens(r), char_tokens(h))
    return total
