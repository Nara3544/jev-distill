"""Synthetic bool, probability, response and throughput contract tests for HTTP bench."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import http_bench


BODY = {"questions": {
    "yesno": {"type": "noul"},
    "kind": {"type": "choice", "criteria": {"x": "A", "y": "B", "z": "C"}},
    "urgency": {"type": "score", "criteria": ["low", "medium", "high"]},
}}
GOOD = {"model": "local-label-A", "answers": {
    "yesno": {"type": "noul", "noul": 0.7, "decision": True},
    "kind": {"type": "choice", "choice": "x", "probabilities": {"x": 0.3333, "y": 0.3333, "z": 0.3333}},
    "urgency": {"type": "score", "score": 0.8, "legend": {"0": "low", "1": "medium", "2": "high"},
                "probabilities": {"0": 0.4, "1": 0.4, "2": 0.2}},
}}


class TestHttpBenchResponse(unittest.TestCase):
    def test_accepts_rounded_clef_and_h2o_variants(self):
        self.assertEqual(http_bench.validate_response(BODY, GOOD), "local-label-A")
        h2o = copy.deepcopy(GOOD)
        h2o["answers"]["kind"]["probabilities"] = {"x": 0.5, "y": 0.3, "z": 0.2}
        self.assertEqual(http_bench.validate_response(BODY, h2o), "local-label-A")

    def test_rejects_missing_partial_or_wrong_contract(self):
        for payload in ({}, {"error": "bad"}, {"model": "local", "answers": []},
                        {"model": "local", "answers": {"kind": GOOD["answers"]["kind"]}}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                http_bench.validate_response(BODY, payload)

    def test_rejects_invalid_values_without_confusing_boolean_with_number(self):
        for key, val in (
            ("yesno", {"type": "noul", "noul": True}),
            ("yesno", {"type": "noul", "noul": float("nan")}),
            ("kind", {"type": "choice", "choice": "not-an-option", "probabilities": {"x": 0.5, "y": 0.3, "z": 0.2}}),
            ("kind", {"type": "choice", "choice": "x", "probabilities": {"x": 0.5, "y": 0.5, "z": 0.5}}),
            ("urgency", {"type": "score", "score": float("inf"), "probabilities": {"0": 0.4, "1": 0.4, "2": 0.2}}),
            ("urgency", {"type": "score", "score": -1, "probabilities": {"0": 0.4, "1": 0.4, "2": 0.2}}),
        ):
            payload = copy.deepcopy(GOOD)
            payload["answers"][key] = val
            with self.subTest(key=key, val=val), self.assertRaises(ValueError):
                http_bench.validate_response(BODY, payload)

    def test_inconsistent_model_field_aborts_in_the_middle(self):
        wrong = {**GOOD, "model": "local-label-B"}
        with patch.object(http_bench, "post", side_effect=(GOOD, wrong, GOOD)):
            with self.assertRaisesRegex(ValueError, "trial 2: response model field changed"):
                http_bench.timed_case("case", "unused", BODY, 3, 0, None)

    def test_warmup_and_middle_trials_leave_no_green_summary(self):
        invalid = copy.deepcopy(GOOD)
        invalid["answers"]["yesno"] = {"type": "noul", "error": "image error"}
        for i, n in ((0, "warmup 1"), (1, "trial 1"), (2, "trial 2")):
            events = [GOOD] * 4
            events[i] = invalid
            with self.subTest(n=n), patch.object(http_bench, "post", side_effect=events):
                with self.assertRaisesRegex(ValueError, n):
                    http_bench.timed_case("case", "unused", BODY, 3, 1, None)

    def test_validation_runs_outside_the_stopwatch(self):
        times = iter((100.0, 100.125))
        with patch.object(http_bench, "post", return_value=GOOD), patch.object(http_bench.time, "perf_counter", side_effect=lambda: next(times)):
            got = http_bench.timed_case("case", "unused", BODY, 1, 0, None, http_bench.ResponseCheck("local-label-A"))
        self.assertEqual(got["p50_ms"], 125.0)
        self.assertEqual(got["answers"], GOOD["answers"])

    def test_checker_state_carries_to_next_case(self):
        shared = http_bench.ResponseCheck()
        with patch.object(http_bench, "post", return_value=GOOD):
            http_bench.timed_case("first", "unused", BODY, 1, 0, None, shared)
        self.assertEqual(shared.model, "local-label-A")
        with patch.object(http_bench, "post", return_value={**GOOD, "model": "other"}):
            with self.assertRaisesRegex(ValueError, "second: warmup 1"):
                http_bench.timed_case("second", "unused", BODY, 1, 1, None, shared)


if __name__ == "__main__":
    unittest.main()
