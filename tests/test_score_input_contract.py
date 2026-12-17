"""Local score-input alignment: no network or model dependencies."""
from __future__ import annotations

import json
import unittest

from jevdistill.api import BadRequest, to_answer, to_records
from jevdistill.schema import MAX_OPTIONS


def record(**kw):
    return to_records({"state": "new meeting note", "questions": [{"type": "score", **kw}]})[0]


class TestScoreInputContract(unittest.TestCase):
    def test_exact_regression_for_unaligned_values(self):
        with self.assertRaisesRegex(BadRequest, "one entry per level"):
            record(levels=["low", "medium", "high"], values=[0, 1])
        with self.assertRaisesRegex(BadRequest, "one entry per level"):
            record(levels=["low", "medium", "high"], values=[0, 1, 2, 3])

    def test_valid_custom_mapping_is_not_reordered(self):
        r = record(levels=["low", "medium", "high"], values=["-2.25", 5.5, 12])
        a = to_answer(r, [0.125, 0.25, 0.625])
        self.assertEqual(a["score"], 8.59375)
        self.assertEqual(a["distribution"], {"low": 0.125, "medium": 0.25, "high": 0.625})
        json.dumps(a, allow_nan=False)

    def test_implicit_values_and_min_max_are_preserved(self):
        r = record(levels=["low", "high"])
        self.assertEqual(r["values"], [0.0, 1.0])
        self.assertEqual(to_answer(r, [0.25, 0.75])["score"], 0.75)
        self.assertEqual(record(min="-1", max=1.0)["values"], [-1.0, 0.0, 1.0])
        self.assertEqual(record()["values"], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

    def test_values_must_be_finite(self):
        for value in (float("nan"), float("inf"), "nan", "-inf", None, True, "not points", {}):
            with self.subTest(value=value), self.assertRaisesRegex(BadRequest, "finite"):
                record(levels=["low", "high"], values=[0, value])

    def test_bad_container_and_duplicate_options(self):
        for labels in (None, [], ["only one"], "bad", {"a": "b", "c": "d"}, [1, "1"]):
            with self.subTest(labels=labels), self.assertRaises(BadRequest):
                record(levels=labels)
        for values in (None, "01", {"low": 0, "high": 1}):
            with self.subTest(values=values), self.assertRaises(BadRequest):
                record(levels=["low", "high"], values=values)
        with self.assertRaisesRegex(BadRequest, "require levels"):
            record(values=[0, 10])

    def test_bounds_before_materialization(self):
        with self.assertRaisesRegex(BadRequest, "at most"):
            record(min=0, max=MAX_OPTIONS)
        self.assertEqual(len(record(min=0, max=MAX_OPTIONS - 1)["options"]), MAX_OPTIONS)
        with self.assertRaisesRegex(BadRequest, "max must be > min"):
            record(min=1, max=1)

    def test_noninteger_range_is_a_client_error(self):
        for kw in ({"min": []}, {"max": "bad"}, {"min": 1.25}, {"max": False}):
            with self.subTest(values=kw), self.assertRaisesRegex(BadRequest, "integers"):
                record(**kw)

    def test_internal_mismatch_cannot_report_success(self):
        for q in ({"type": "score", "levels": ["low", "high"]}, {"type": "noul"},
                  {"type": "choice", "options": ["one", "two"]}):
            r = to_records({"questions": [q]})[0]
            with self.subTest(q=q), self.assertRaisesRegex(ValueError, "prediction length"):
                to_answer(r, [1.0])

    def test_choice_duplicates_cannot_erase_probability_entries(self):
        with self.assertRaisesRegex(BadRequest, "distinct labels"):
            to_records({"questions": [{"type": "choice", "choices": [1, "1", 2]}]})
        r = to_records({"questions": [{"type": "choice", "choices": ["a", "b"]}]})[0]
        self.assertEqual(to_answer(r, [0.25, 0.75])["probabilities"], {"a": 0.25, "b": 0.75})


if __name__ == "__main__":
    unittest.main()
