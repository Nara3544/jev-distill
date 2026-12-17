"""convert.py（実データの形）と overlap.py のテスト（2026-12-17 追加）。ダウンロードしない。"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jevdistill.convert import jeval_row, option_text, sii_row  # noqa: E402
from jevdistill.overlap import OverlapIndex, check_targets  # noqa: E402


class TestSii(unittest.TestCase):
    def test_noul_reordered_to_false_true(self):
        # SII の noul は [yes, no] の順。共通形式は [false, true]
        r = sii_row({"id": "x", "source": "civil_comments", "type": "noul", "state": "s", "question": "toxic?",
                     "options": [{"key": "yes", "desc": "The comment is toxic."},
                                 {"key": "no", "desc": "The comment is not toxic."}],
                     "train_target": [0.9, 0.1], "gold_target": [0.0, 1.0]}, 0)
        self.assertEqual(r["options"], ["false", "true"])
        self.assertEqual(r["target"], [0.1, 0.9])
        self.assertEqual(r["gold"], [1.0, 0.0])
        self.assertEqual(r["option_texts"], ["no: The comment is not toxic.", "yes: The comment is toxic."])

    def test_choice_texts(self):
        self.assertEqual(option_text("A", "turns right"), "turns right")
        self.assertEqual(option_text("SUPPORTS", "supports"), "supports")
        self.assertEqual(option_text("restaurant_reviews", "null"), "restaurant reviews")
        self.assertEqual(option_text("entailment", "The premise entails."), "entailment: The premise entails.")

    def test_many_options_kept(self):
        opts = [{"key": f"k{i}", "desc": "null"} for i in range(150)]
        t = [0.0] * 150
        t[3] = 1.0
        r = sii_row({"id": "c", "type": "choice", "options": opts, "train_target": t, "question": "q", "state": "s"}, 0)
        self.assertEqual(len(r["options"]), 150)


class TestJeval(unittest.TestCase):
    def test_choice(self):
        r = jeval_row({"id": "j", "source": "arc", "state": "s", "question_type": "choice",
                       "questions_json": json.dumps({"q": {"type": "choice", "instructions": "i",
                                                           "criteria": {"opt_1": "a", "opt_2": "b"}}}),
                       "label_json": '"opt_2"'}, 0)
        self.assertEqual(r["options"], ["a", "b"])
        self.assertEqual(r["gold"], [0.0, 1.0])

    def test_noul_and_score(self):
        r = jeval_row({"id": "j", "state": "s", "question_type": "noul",
                       "questions_json": json.dumps({"h": {"type": "noul", "instructions": "i",
                                                           "criteria": {"true": "T", "false": "F"}}}),
                       "label_json": "1"}, 0)
        self.assertEqual(r["gold"], [0.0, 1.0])
        self.assertEqual(r["option_texts"], ["no: F", "yes: T"])
        r = jeval_row({"id": "j", "state": "s", "question_type": "noul",
                       "questions_json": json.dumps({"h": {"type": "noul", "instructions": "i"}}), "label_json": "0"}, 0)
        self.assertEqual(r["gold"], [1.0, 0.0])
        r = jeval_row({"id": "j", "state": "s", "question_type": "score",
                       "questions_json": json.dumps({"h": {"type": "score", "instructions": "i",
                                                           "criteria": ["a", "b", "c"]}}), "label_json": "2"}, 0)
        self.assertEqual(r["values"], [0.0, 1.0, 2.0])
        self.assertEqual(r["gold_value"], 2.0)


class TestOverlap(unittest.TestCase):
    def test_methods(self):
        long_doc = "This agreement between the parties covers confidential information " * 5
        jev = [{"id": "e1", "state": "What's my  balance?", "question": "Which intent?"},
               {"id": "e2", "state": long_doc + " unique tail", "question": "q2"}]
        idx = OverlapIndex(jev)
        self.assertEqual(idx.match({"state": "whats my balance", "question": "other"}), "exact_state")
        self.assertEqual(idx.match({"state": "Preamble. " + long_doc[:150], "question": "x"}), "shingle")
        self.assertIsNone(idx.match({"state": "totally different text here", "question": "x"}))

    def test_check_targets(self):
        rows = [{"id": "a", "type": "choice", "options": ["x", "y"], "target": [0.5, 0.5]},
                {"id": "b", "type": "choice", "options": ["x", "y"], "target": [0.9, 0.3]},
                {"id": "c", "type": "choice", "options": ["x", "y", "z"], "target": [1.0, 0.0]}]
        r = check_targets(rows)
        self.assertEqual(r["bad"], 2)
        self.assertEqual(r["bad_ids"], ["b", "c"])


if __name__ == "__main__":
    unittest.main()
