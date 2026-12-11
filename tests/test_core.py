import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from indicasr_bench.judge import Judge, parse_judgement
from indicasr_bench.metrics import cer, corpus_wer, edit_counts, wer
from indicasr_bench.noise import add_noise_at_snr
from indicasr_bench.normalize import normalize
from indicasr_bench.report import aggregate, score_rows, to_markdown


class MetricsTest(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(wer("a b c", "a b c"), 0.0)

    def test_breakdown(self):
        c = edit_counts("a b c d".split(), "a c d e".split())
        self.assertEqual((c.substitutions, c.deletions, c.insertions), (0, 1, 1))
        self.assertAlmostEqual(c.rate, 2 / 4)
        c = edit_counts("the cat sat".split(), "the bat sat".split())
        self.assertEqual((c.substitutions, c.deletions, c.insertions), (1, 0, 0))

    def test_empty_reference(self):
        self.assertEqual(wer("", ""), 0.0)
        self.assertEqual(wer("", "extra"), 1.0)

    def test_cer_ignores_spaces(self):
        self.assertEqual(cer("ab cd", "abcd"), 0.0)

    def test_telugu(self):
        self.assertAlmostEqual(wer("నేను రేపు హైదరాబాద్ వెళ్తాను", "నేను రేపు హైదరాబాదు వెళ్తాను"), 0.25)

    def test_corpus_is_pooled(self):
        c = corpus_wer(["a b", "c d e f"], ["a x", "c d e f"])
        self.assertAlmostEqual(c.rate, 1 / 6)


class NormalizeTest(unittest.TestCase):
    def test_danda_punct_digits(self):
        self.assertEqual(normalize("मुझे ३ टिकट चाहिए।"), "मुझे 3 टिकट चाहिए")

    def test_zero_width_and_case(self):
        self.assertEqual(normalize("Hello‌  WORLD!"), "hello world")

    def test_telugu_digits(self):
        self.assertEqual(normalize("౧౨ గంటలకు"), "12 గంటలకు")


class JudgeTest(unittest.TestCase):
    def test_parse_wrapped_json(self):
        j = parse_judgement('Sure: {"intent_score": 0, "intent_explanation": "x", '
                            '"reference_entities": ["3", "tickets"], "preserved_entities": ["3"]}')
        self.assertEqual(j.intent_score, 0)
        self.assertAlmostEqual(j.entity_score, 0.5)

    def test_bad_intent_rejected(self):
        with self.assertRaises(ValueError):
            parse_judgement('{"intent_score": 2}')

    def test_cache_and_exact_match(self):
        calls = []

        def fake_chat(prompt):
            calls.append(prompt)
            return json.dumps({"intent_score": 1, "entity_score": 1.0, "intent_explanation": "ok",
                               "reference_entities": [], "preserved_entities": []})

        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / "c.jsonl"
            Judge(fake_chat, cache).judge("a b", "a c", "hindi")
            Judge(fake_chat, cache).judge("a b", "a c", "hindi")  # served from disk cache
            Judge(fake_chat, cache).judge("same", "same", "hindi")  # exact match, no call
        self.assertEqual(len(calls), 1)


class NoiseTest(unittest.TestCase):
    def test_snr(self):
        t = np.linspace(0, 1, 16000, dtype=np.float32)
        clean = 0.5 * np.sin(2 * np.pi * 220 * t)
        noisy = add_noise_at_snr(clean, 10.0, seed=1)
        noise = noisy - clean
        snr = 10 * np.log10(np.mean(clean**2) / np.mean(noise**2))
        self.assertAlmostEqual(snr, 10.0, delta=0.5)


class ReportTest(unittest.TestCase):
    def test_aggregate(self):
        rows = [
            {"model": "m", "language": "hindi", "snr_db": None, "reference": "a b", "hypothesis": "a b"},
            {"model": "m", "language": "hindi", "snr_db": None, "reference": "c d", "hypothesis": "c x"},
        ]
        table = aggregate(score_rows(rows))
        self.assertEqual(table[0]["n"], 2)
        self.assertAlmostEqual(table[0]["wer"], 0.25)
        self.assertIn("| model |", to_markdown(table))


if __name__ == "__main__":
    unittest.main()
