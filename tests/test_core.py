"""モデルを読まずに確かめられる部分のテスト。  python -m unittest discover -s tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jevdistill import api, encoder_inputs, metrics, prompt, schema  # noqa: E402


class FakeTok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=None):
        s = "".join(f"<|{m['role']}|>{m['content']}" for m in messages)
        return s + "<|assistant|>" + ("<think></think>" if enable_thinking is False else "")


class OldTok(FakeTok):
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return super().apply_chat_template(messages, tokenize, add_generation_prompt)


class TestSchema(unittest.TestCase):
    def test_sii_row(self):
        row = {"id": "x1", "type": "choice", "state": "s", "question": "q",
               "options": ["a", "b", "c"], "gold_target": [0, 1, 0], "train_target": [0.2, 0.7, 0.1]}
        r = schema.normalize(row)
        self.assertEqual(r["options"], ["a", "b", "c"])
        self.assertAlmostEqual(sum(r["target"]), 1.0)
        self.assertEqual(r["gold"], [0.0, 1.0, 0.0])

    def test_noul_and_string_gold(self):
        r = schema.normalize({"type": "noul", "state": "", "question": "q", "answer": "yes"})
        self.assertEqual(r["options"], ["false", "true"])
        self.assertEqual(r["gold"], [0.0, 1.0])
        r = schema.normalize({"type": "choice", "question": "q", "options": '["x","y"]', "answer": "B"})
        self.assertEqual(r["gold"], [0.0, 1.0])

    def test_rejects(self):
        self.assertIsNone(schema.normalize({"type": "essay", "question": "q"}))
        self.assertIsNone(schema.normalize({"type": "choice", "question": "q", "options": ["one"]}))

    def test_content_key_ignores_spacing(self):
        a = {"state": "Hello  World", "question": "Q"}
        b = {"state": "hello world", "question": " q "}
        self.assertEqual(schema.content_key(a), schema.content_key(b))


class TestPrompt(unittest.TestCase):
    def test_build(self):
        rec = {"type": "choice", "state": "st", "question": "qq", "options": ["x", "y"]}
        p = prompt.build_prompt(rec, FakeTok())
        self.assertTrue(p.endswith(prompt.ANSWER_PREFIX))
        self.assertIn("(A) x", p)
        self.assertIn("(B) y", p)
        self.assertIn("<think></think>", p)
        self.assertTrue(prompt.build_prompt(rec, OldTok()).endswith(prompt.ANSWER_PREFIX))


class WordTok:
    """単語ごとに id を振る偽トークナイザ（エンコーダ入力のテスト用）。"""
    mask_token_id, cls_token_id, sep_token_id, pad_token_id = 1, 2, 3, 0

    def __init__(self):
        self.vocab = {}

    def encode(self, s, add_special_tokens=False):
        return [self.vocab.setdefault(w, 10 + len(self.vocab)) for w in s.split()]


class TestEncoderInputs(unittest.TestCase):
    def test_markers_point_at_mask(self):
        tok = WordTok()
        rec = {"type": "choice", "state": "a b c", "question": "which one", "options": ["x", "y z", "w"]}
        e = encoder_inputs.build_encoder_inputs(rec, tok, max_len=64)
        self.assertEqual(e["n_options"], 3)
        self.assertEqual([e["input_ids"][m] for m in e["markers"]], [1, 1, 1])
        self.assertEqual(e["input_ids"][0], 2)
        self.assertEqual(e["input_ids"][-1], 3)
        self.assertFalse(e["truncated"])

    def test_state_truncated_options_kept(self):
        tok = WordTok()
        rec = {"type": "noul", "state": " ".join(f"w{i}" for i in range(500)), "question": "ok?",
               "options": ["false", "true"]}
        e = encoder_inputs.build_encoder_inputs(rec, tok, max_len=40)
        self.assertEqual(len(e["input_ids"]), 40)
        self.assertTrue(e["truncated"])
        self.assertEqual(e["n_options"], 2)
        self.assertTrue(all(e["input_ids"][m] == 1 for m in e["markers"]))

    def test_too_many_options(self):
        rec = {"type": "choice", "state": "", "question": "q", "options": [f"o{i}" for i in range(30)]}
        self.assertIsNone(encoder_inputs.build_encoder_inputs(rec, WordTok(), max_len=20))


class TestMetrics(unittest.TestCase):
    def test_perfect(self):
        p = [[0.0, 1.0], [1.0, 0.0]]
        g = [[0, 1], [1, 0]]
        self.assertEqual(metrics.accuracy(p, g), 1.0)
        self.assertAlmostEqual(metrics.ece(p, g), 0.0)
        self.assertAlmostEqual(metrics.brier_raw(p, g), 0.0)

    def test_overconfident_ece(self):
        p = [[0.9, 0.1]] * 10
        g = [[1, 0]] * 5 + [[0, 1]] * 5
        self.assertAlmostEqual(metrics.accuracy(p, g), 0.5)
        self.assertAlmostEqual(metrics.ece(p, g), 0.4, places=6)

    def test_temperature_fit_softens_overconfidence(self):
        import math
        lp = [[math.log(0.99), math.log(0.01)]] * 10
        g = [[1, 0]] * 7 + [[0, 1]] * 3
        T = metrics.fit_temperature(lp, g)
        self.assertGreater(T, 1.0)
        p = metrics.apply_temperature(lp[0], T)
        self.assertAlmostEqual(p[0], 0.7, delta=0.05)

    def test_summarize_score(self):
        recs = [{"type": "score", "gold": [0, 0, 1], "values": [0, 1, 2]},
                {"type": "choice", "gold": [1, 0]}]
        s = metrics.summarize(recs, [[0, 0.5, 0.5], [0.8, 0.2]])
        self.assertAlmostEqual(s["score_mae"], 0.5)
        self.assertEqual(s["acc"], 1.0)


class TestApi(unittest.TestCase):
    def test_roundtrip(self):
        body = {"state": "mail", "questions": [
            {"id": "r", "type": "noul", "question": "reply?"},
            {"id": "k", "type": "choice", "question": "kind", "options": ["a", "b", "c"]},
            {"id": "u", "type": "score", "question": "urgency", "min": 0, "max": 2}]}
        recs = api.to_records(body)
        self.assertEqual([r["type"] for r in recs], ["noul", "choice", "score"])
        a = [api.to_answer(recs[0], [0.3, 0.7]),
             api.to_answer(recs[1], [0.1, 0.6, 0.3]),
             api.to_answer(recs[2], [0.0, 0.5, 0.5])]
        self.assertTrue(a[0]["value"])
        self.assertEqual(a[1]["choice"], "b")
        self.assertAlmostEqual(a[2]["score"], 1.5)
        self.assertIn("error", api.to_answer(recs[0], None))

    def test_bad(self):
        with self.assertRaises(api.BadRequest):
            api.to_records({"state": "x", "questions": []})
        with self.assertRaises(api.BadRequest):
            api.to_records({"questions": [{"type": "choice", "options": ["only"]}]})
        with self.assertRaises(api.BadRequest):
            api.to_records({"questions": [{"type": "score", "min": 3, "max": 3}]})


if __name__ == "__main__":
    unittest.main()
