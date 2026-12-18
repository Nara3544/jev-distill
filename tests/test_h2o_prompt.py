"""H2O 生徒の問いの組み立てが本番（shim + facade）と同じかを確かめる。重みは読まない（トークナイザだけ）。

    .venv-h2o/bin/python -m unittest tests/test_h2o_prompt.py
"""
import importlib.util
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill.h2o_prompt import DEFAULT_MODEL, H2OPrompt, permute, row_to_question, unpermute  # noqa: E402

HAVE_MODEL = os.path.exists(os.path.join(DEFAULT_MODEL, "h2o_lightning_shim.py"))
HAVE_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(HAVE_MODEL and HAVE_TRANSFORMERS, "H2O のモデルフォルダか transformers がない")
class TestH2OPrompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.p = H2OPrompt()
        cls.tok = AutoTokenizer.from_pretrained(os.path.join(DEFAULT_MODEL, "tokenizer"))

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def test_labels_are_single_tokens(self):
        ids = self.p.label_token_ids(self.enc)
        self.assertEqual(len(ids), len(self.p.contract.labels))
        self.assertEqual(len(set(ids.values())), len(ids))

    def test_text_prompt_shape(self):
        q = {"type": "choice", "instructions": "種類は", "criteria": {"a": "予定", "b": "請求"}}
        text, names, labels = self.p.text_prompt("受信メール: 明日の会議", q)
        self.assertEqual(names, ["a", "b"])
        self.assertEqual(labels, ["A", "B"])
        self.assertTrue(text.endswith("<think>\n\n</think>\n\nAnswer:"))
        self.assertIn("record: 受信メール: 明日の会議\nquestion: 種類は\noptions:\nA) a: 予定\nB) b: 請求", text)

    def test_image_prompt_matches_facade_chat_template(self):
        """facade は chat template（continue_final_message）で画像の問いを組む。shim の文字列と同じになること。"""
        q = {"type": "noul", "instructions": "保存は成功したか"}
        text, _n, _l = self.p.image_prompt("画面", q, 1)
        msgs, _t, _n2, _d, _l2 = self.p.contract.image_prompt(self.p.state_text("画面"), q, ["data:x"])
        conv = []
        for m in msgs:
            c = m["content"]
            if isinstance(c, list):
                c = [{"type": "image"} if part["type"] == "image_url" else part for part in c]
            conv.append({"role": m["role"], "content": c})
        ref = self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False, continue_final_message=True)
        self.assertEqual(self.enc(text), self.enc(ref))

    def test_noul_reorder(self):
        row = {"type": "noul", "question": "toxic?", "options": ["false", "true"],
               "option_texts": ["no: not toxic", "yes: toxic"], "target": [0.9, 0.1], "gold": [1.0, 0.0]}
        q, perm = row_to_question(row)
        self.assertEqual(perm, [1, 0])
        self.assertEqual(q["criteria"], {"true": "toxic", "false": "not toxic"})
        self.assertEqual(permute(row["target"], perm), [0.1, 0.9])
        self.assertEqual(unpermute([0.1, 0.9], perm), [0.9, 0.1])
        text, names, _ = self.p.text_prompt("x", q)
        self.assertEqual(names, ["true", "false"])

    def test_rows_from_data_convert(self):
        for name in ("train.jsonl", "jeval.jsonl"):
            path = os.path.join(ROOT, "data", name)
            if not os.path.exists(path):
                continue
            seen = set()
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r["type"] in seen:
                        continue
                    seen.add(r["type"])
                    q, perm = row_to_question(r)
                    text, names, labels = self.p.text_prompt(r["state"], q)
                    self.assertEqual(len(names), len(r["options"]))
                    self.assertEqual(sorted(perm), list(range(len(perm))))


if __name__ == "__main__":
    unittest.main()
