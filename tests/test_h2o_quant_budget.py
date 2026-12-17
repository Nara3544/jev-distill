"""外部パッケージや実モデル不要: python -m unittest discover -s tests -p test_h2o_quant_budget.py"""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import h2o_quant_budget as qb  # noqa: E402


MIB = 1 << 20
SMOKE = 5_644_330_102


class QuantBudgetTest(unittest.TestCase):
    def setUp(self):
        self.plans = dict(qb.presets())

    def test_layout_and_8bit_payload(self):
        self.assertEqual(len(qb.PROJECTIONS), 200)
        counts = {group: sum(h * w for g, h, w in qb.PROJECTIONS.values() if group == g)
                  for group in ("mlp", "delta", "full")}
        self.assertEqual(counts, {"mlp": 2_264_924_160, "delta": 1_006_632_960, "full": 293_601_280})
        self.assertEqual(qb.estimate({})["projection_payload_bytes"], sum(counts.values()) * 17 // 16)
        self.assertNotIn("if_other_allocations_unchanged", qb.estimate({}))

    def test_known_mlp_delta(self):
        report = qb.estimate(self.plans["mlp4_delta8_full8"], baseline=SMOKE)
        self.assertEqual(report["projection_savings_bytes"], 1080 * MIB)
        self.assertEqual(report["if_other_allocations_unchanged"],
                         {"mlx_peak_bytes": 4_511_868_022, "headroom_bytes": -511_868_022})

    def test_half_four_equals_all_six_for_mlp(self):
        half = {k: 4 for k in qb.PROJECTIONS if ".mlp." in k and int(k.split(".")[3]) % 2 == 0}
        six = self.plans["mlp6_delta8_full8"]
        self.assertEqual(qb.estimate(half), qb.estimate(six))
        self.assertEqual(qb.estimate(six)["projection_savings_bytes"], 540 * MIB)

    def test_446_can_exceed_budget_with_adapters(self):
        plan = self.plans["mlp4_delta4_full6"]
        trial = qb.estimate(plan, rank=16, baseline=SMOKE)
        self.assertEqual(trial["added_all_projection_lora_bytes"], 121_896_960)
        self.assertEqual(trial["savings_by_group_bytes"],
                         {"mlp": 1080 * MIB, "delta": 480 * MIB, "full": 70 * MIB})
        self.assertEqual(trial["if_other_allocations_unchanged"]["headroom_bytes"], -57_048_182)

    def test_alternative_units_and_dtypes(self):
        plan = self.plans["mlp4_delta4_full4"]
        r = qb.estimate(plan, baseline=SMOKE, budget=4 * 2**30, rank=8, adapter_bytes=2, scale_bytes=4)
        self.assertEqual(r["projection_payload_bytes"], 3400 * MIB * 5 // 8)
        self.assertEqual(r["projection_savings_bytes"], 1700 * MIB)
        self.assertEqual(r["net_static_savings_bytes"], 1700 * MIB - 30_474_240)
        self.assertEqual(r["if_other_allocations_unchanged"]["headroom_bytes"],
                         4 * 2**30 - SMOKE + r["net_static_savings_bytes"])

    def test_mixed_864_and_names(self):
        plan = {"language_model.model.layers.0.linear_attn.out_proj": 6,
                "language_model.model.layers.3.self_attn.q_proj": 4}
        report = qb.estimate(plan)
        self.assertEqual(report["savings_by_group_bytes"],
                         {"mlp": 0, "delta": 2_621_440, "full": 10 * MIB})
        self.assertEqual(report["projection_savings_bytes"], 13_107_200)

    def test_invalid_plan_and_inputs(self):
        key = "language_model.model.layers.0.mlp.gate_proj"
        for plan in ([], None, {"vision_tower": 4}, {key: 5}, {key: 6.0}, {key: False},
                     {"language_model.model.layers.0.self_attn.q_proj": 4}):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                qb.estimate(plan)
        for args in ({"baseline": 12}, {"rank": -1}, {"budget": 0}, {"scale_bytes": 1}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                qb.estimate({}, **args)

    def test_duplicate_key(self):
        path = Mock()
        path.read_text.return_value = '{"layer": 6, "layer": 4}'
        with self.assertRaises(ValueError):
            qb.read_json(path)

    def test_config_validation(self):
        tc = dict(qb.DIMS, layer_types=qb.TYPES)
        cfg = {"text_config": tc, "quantization": qb.BASE}
        qb.check_config(cfg)
        for bad in (None, {}, dict(cfg, text_config=dict(tc, hidden_size=1024)),
                    dict(cfg, text_config=dict(tc, layer_types=qb.TYPES[::-1])),
                    dict(cfg, quantization=dict(qb.BASE, bits=6)),
                    dict(cfg, quantization=dict(qb.BASE, bits=8.0)),
                    dict(cfg, quantization_config=dict(qb.BASE, bits=4))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                qb.check_config(bad)
