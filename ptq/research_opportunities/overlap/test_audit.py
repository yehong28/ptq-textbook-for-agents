"""Synthetic checks only. Run python -B test_audit.py from this directory."""
from fractions import Fraction
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from audit import audit, tokens

HERE = Path(__file__).resolve().parent


class AuditChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cal = Path(tmp.name) / "cal.jsonl"
        self.test = Path(tmp.name) / "test.jsonl"

    @staticmethod
    def save(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def run_case(self, cal, test, **kwargs):
        self.save(self.cal, cal)
        self.save(self.test, test)
        return audit(self.cal, self.test, **kwargs)

    def test_examples(self):
        result = audit(HERE / "example_calibration.jsonl", HERE / "example_heldout.jsonl")
        self.assertEqual(result["summary"]["flagged_pairs"], 5)
        self.assertEqual(result["summary"]["flagged_heldout_rows"], 3)
        self.assertEqual(result["summary"]["skipped_short_completions"], 1)
        flags = [r["flags"] for r in result["matches"]]
        self.assertEqual(flags, [["stem_exact", "stem_options_exact"], ["stem_exact"],
                                 ["near_stem_candidate"], ["heldout_completion_span"],
                                 ["heldout_completion_span"]])
        self.assertNotIn("northern", json.dumps(result))

    def test_repeat_options_and_missing_options(self):
        result = self.run_case(
            [{"id": "1", "stem": "Ｃａｆé?", "options": ["a", "a", "b"]}],
            [{"id": "yes", "stem": "cafe\u0301", "options": ["A", "b", "A"]},
             {"id": "no", "stem": "Café", "options": ["a", "b", "b"]},
             {"id": "none", "stem": "Café"}])
        flags = {r["heldout_id"]: r["flags"] for r in result["matches"]}
        self.assertEqual(flags["no"], ["stem_exact"])
        self.assertEqual(flags["none"], ["stem_exact"])
        self.assertIn("stem_options_exact", flags["yes"])
        self.assertNotEqual(tokens("3 − 2"), tokens("3 + 2"))

    def test_completion_boundaries_and_short_threshold(self):
        result = self.run_case(
            [{"id": "a", "stem": "a question", "options": ["one two", "three four"]},
             {"id": "b", "text": "someone two three four"},
             {"id": "c", "completion": "one two three four one two three four"}],
            [{"id": "t", "completion": "one two three four"}])
        self.assertEqual([r["calibration_id"] for r in result["matches"]], ["c"])
        result = self.run_case([{"id": "a", "text": "Blue moon"}],
                               [{"id": "b", "completion": "moon"}], min_completion=1)
        self.assertEqual(result["summary"]["flagged_pairs"], 1)

    def test_index_matches_exhaustive_pairs(self):
        rng = random.Random(2026)
        words = list("abcdefghijklmno")

        def make(prefix):
            return [{"id": prefix + str(i), "stem": " ".join(rng.sample(words, rng.randint(4, 11)))}
                    for i in range(50)]

        cal, test = make("C"), make("T")
        for threshold in (Fraction(1, 2), Fraction(4, 5), Fraction(1)):
            result = self.run_case(cal, test, threshold=threshold)
            actual = {(r["calibration_id"], r["heldout_id"]) for r in result["matches"]
                      if "near_stem_candidate" in r["flags"]}
            expected = set()
            for c in cal:
                for t in test:
                    a, b = set(tokens(c["stem"])), set(tokens(t["stem"]))
                    if min(len(a), len(b)) >= 5 and c["stem"] != t["stem"]:
                        if Fraction(len(a & b), len(a | b)) >= threshold:
                            expected.add((c["id"], t["id"]))
            self.assertEqual(actual, expected)

    def test_failures(self):
        a = {"id": "1", "stem": "oak"}
        for bad in [[a, a], [{"id": "2", "stem": "!!!"}], [{"id": "3", "optionz": ["x"]}], []]:
            with self.assertRaises(ValueError):
                self.run_case(bad, [a])
        for threshold in ["1/0", -0.01, 0, 2]:
            with self.assertRaises(ValueError):
                self.run_case([a], [a], threshold=threshold)
        with self.assertRaisesRegex(ValueError, "limit exceeded"):
            self.run_case([a], [a, {"id": "2", "stem": "oak"}], max_checks=1)

    def test_cli_preserves_existing_files(self):
        self.run_case([{"id": "a", "stem": "a"}], [{"id": "b", "stem": "b"}])
        original = self.cal.read_bytes()
        result = subprocess.run([sys.executable, "-B", str(HERE / "audit.py"),
                                 str(self.cal), str(self.test), "--output", str(self.cal)],
                                capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(original, self.cal.read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=2)
