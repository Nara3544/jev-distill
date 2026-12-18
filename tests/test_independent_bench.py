"""独立最終評価ベンチ（ib-v1）のテスト。CPU だけ。モデル・重み・ネットワークを使わず、一時フォルダにだけ書く。

  .venv-h2o/bin/python -m unittest tests.test_independent_bench
画像を描くテストは Pillow とヒラギノ（macOS）が無いと飛ばす。
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jevdistill import independent_bench as ib  # noqa: E402

try:
    import PIL  # noqa: F401

    from jevdistill.independent_bench_draw import fonts_available

    HAVE_DRAW = fonts_available()
except Exception:  # noqa: BLE001
    HAVE_DRAW = False


def small_templates(pairs=2, images=True):
    out = {}
    for n, t in ib.load_templates().items():
        if t.kind == "image" and not images:
            continue
        t2 = copy.copy(t)
        t2.pairs = min(t.pairs, pairs)
        out[n] = t2
    return out


def text_rows():
    rows, used = [], set()
    for t in ib.load_templates().values():
        if t.kind == "text":
            rows += ib.build_rows(t, ib.DEFAULT_SEED, used=used)
    return rows


def perfect(rows):
    return {r["id"]: {"p": [0.9 if g == 1.0 else 0.1 / (len(r["gold"]) - 1) for g in r["gold"]]} for r in rows}


class TestTextRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = text_rows()

    def test_counts_and_format(self):
        tm = ib.load_templates()
        self.assertEqual(sum(2 * t.pairs for t in tm.values()), 1000)
        for r in self.rows:
            self.assertEqual(r["split"], "final_eval_only")
            self.assertIsNone(r["target"])
            self.assertTrue(r["rationale"])
            if r["type"] == "noul":
                self.assertEqual(r["options"], ["true", "false"])
            else:
                self.assertEqual(len(r["options"]), len(r["option_keys"]))
                self.assertEqual(len(set(r["option_keys"])), len(r["option_keys"]))

    def test_check_rows_clean(self):
        errs, warns, stats = ib.check_rows(self.rows)
        self.assertEqual(errs, [])

    def test_pairs_flip_and_share_question(self):
        by = {}
        for r in self.rows:
            by.setdefault(r["pair_id"], []).append(r)
        for pid, (a, b) in by.items():
            self.assertNotEqual(a["gold"], b["gold"], pid)
            self.assertEqual(a["question"], b["question"], pid)
            self.assertEqual(a["options"], b["options"], pid)
            self.assertNotEqual(a["state"], b["state"], pid)

    def test_gold_tamper_detected(self):
        rows = copy.deepcopy(self.rows)
        r = next(x for x in rows if x["type"] == "choice")
        g = r["gold"]
        r["gold"] = g[1:] + g[:1]
        errs, _, _ = ib.check_rows(rows)
        self.assertTrue(any("gold" in e for e in errs))

    def test_text_tamper_detected(self):
        rows = copy.deepcopy(self.rows)
        rows[3]["state"] = rows[3]["state"] + "（追記）"
        errs, _, _ = ib.check_rows(rows)
        self.assertTrue(any("state" in e for e in errs))

    def test_bias_shortcuts_fail(self):
        rep = ib.bias_report(self.rows)
        self.assertEqual(rep["noul_true_rate"], 0.5)
        for name in ("always_first", "always_last", "always_true", "always_false"):
            self.assertEqual(rep["shortcuts"][name]["pair_acc"], 0.0, name)
        pos = rep["choice_gold_position"]["4"]
        self.assertLessEqual(max(pos.values()) - min(pos.values()), 12)

    def test_deterministic(self):
        again = text_rows()
        self.assertEqual([ib.row_sha(r) for r in again], [ib.row_sha(r) for r in self.rows])

    def test_compat_with_row_to_question(self):
        from jevdistill.h2o_prompt import row_to_question

        for r in self.rows:
            q, perm = row_to_question(r)
            if r["type"] == "noul":
                self.assertEqual([r["options"][j] for j in perm], ["true", "false"])
                self.assertEqual(set(q["criteria"]), {"true", "false"})
            else:
                self.assertEqual(list(q["criteria"]), r["option_keys"])


class TestScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = text_rows()

    def test_perfect_and_first(self):
        rep, _ = ib.score(self.rows, perfect(self.rows))
        self.assertEqual(rep["overall"]["acc"], 1.0)
        self.assertEqual(rep["overall"]["pair_acc"], 1.0)
        first = {r["id"]: {"p": [1.0] + [0.0] * (len(r["gold"]) - 1)} for r in self.rows}
        rep, _ = ib.score(self.rows, first)
        self.assertEqual(rep["overall"]["pair_acc"], 0.0)
        self.assertGreater(rep["overall"]["overconfident"], 0)
        self.assertIn("business", rep["by_domain"])

    def test_tie_is_wrong_and_missing_counts(self):
        r = self.rows[0]
        preds = perfect(self.rows)
        preds[r["id"]] = {"p": [0.5] * len(r["gold"])}
        del preds[self.rows[1]["id"]]
        rep, per = ib.score(self.rows, preds)
        self.assertEqual(rep["overall"]["missing"], 1)
        self.assertFalse(next(x for x in per if x["id"] == r["id"])["correct"])

    def test_prediction_formats(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "p.jsonl")
            r0, r1 = self.rows[0], self.rows[1]
            r2 = next(x for x in self.rows[2:] if x["type"] == "choice")
            ib.write_jsonl(p, [{"id": r0["id"], "p": r0["gold"]}, {"row": {"id": r1["id"]}, "p": r1["gold"]},
                               {"id": r2["id"], "answer": r2["answer"]}])
            preds = ib.load_predictions(p)
            rep, per = ib.score([r0, r1, r2], preds)
            self.assertEqual(rep["overall"]["acc"], 1.0)
            ib.write_jsonl(p, [{"id": r0["id"], "p": r0["gold"]}, {"id": r0["id"], "p": r0["gold"]}])
            with self.assertRaises(ValueError):
                ib.load_predictions(p)

    def test_compare_verdicts(self):
        base = perfect(self.rows)
        same = ib.compare(self.rows, base, base)
        self.assertEqual(same["verdict"], "pass")
        worse = dict(base)
        for r in self.rows:
            if r["domain"] == "numeric" and r["id"].endswith("-0"):
                worse[r["id"]] = {"p": [0.95 if g == 0.0 and i == r["gold"].index(0.0) else 0.05 / (len(r["gold"]) - 1)
                                        for i, g in enumerate(r["gold"])]}
        rep = ib.compare(self.rows, base, worse)
        self.assertEqual(rep["verdict"], "reject")
        self.assertGreater(rep["pairs"]["regressed_both_correct"], 0)
        self.assertGreater(rep["overconfident"]["new"], 0)
        miss = dict(base)
        miss.pop(self.rows[0]["id"])
        self.assertEqual(ib.compare(self.rows, base, miss)["verdict"], "incomplete")

    def test_ledger_limits_candidates(self):
        with tempfile.TemporaryDirectory() as td:
            led = os.path.join(td, "ledger.jsonl")
            for i in range(3):
                ib.ledger_check_and_append({"digest": "d", "role": "candidate", "pred_sha256": f"s{i}"}, path=led)
            ib.ledger_check_and_append({"digest": "d", "role": "candidate", "pred_sha256": "s1"}, path=led)  # 同じ予測は数えない
            ib.ledger_check_and_append({"digest": "d", "role": "base", "pred_sha256": "b"}, path=led)
            with self.assertRaises(SystemExit):
                ib.ledger_check_and_append({"digest": "d", "role": "candidate", "pred_sha256": "s9"}, path=led)
            e = ib.ledger_check_and_append({"digest": "d", "role": "candidate", "pred_sha256": "s9"}, path=led,
                                           override="再評価の理由")
            self.assertEqual(e["override"], "再評価の理由")

    def test_predict_with_fake_student(self):
        """h2o_eval.run を通した予測 CLI の関数（本番と同じ並べ替え）を、偽の生徒で確かめる。"""
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import predict_independent_bench as pib
        from jevdistill.h2o_prompt import permute, row_to_question

        class Fake:
            def prepare(self, row):
                if "q" in row:
                    names, perm = list(row["q"]["criteria"]), list(range(len(row["gold"])))
                else:
                    q, perm = row_to_question(row)
                    names = list(q["criteria"]) if isinstance(q.get("criteria"), dict) else ["true", "false"]
                return {"n_tokens": 10, "perm": perm, "names": names, "label_key": list(range(len(perm))), "ids": [1, 2],
                        "gold": permute(row["gold"], perm)}

            def predict(self, prep, use_vision_cache=False):
                return [0.8 if g == 1.0 else 0.2 / (len(prep["gold"]) - 1) for g in prep["gold"]]

        rows = self.rows[:40]
        out = pib.predict(Fake(), rows)
        preds = {o["id"]: {"p": o["p"]} for o in out}
        rep, _ = ib.score(rows, preds)
        self.assertEqual(rep["overall"]["acc"], 1.0)


class TestLeakGuards(unittest.TestCase):
    def test_existing_overlap_and_guard(self):
        rows = text_rows()[:6]
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "data", "x"))
            ib.write_jsonl(os.path.join(td, "data", "x", "train.jsonl"),
                           [{"id": "t1", "state": rows[0]["state"], "question": rows[0]["question"]},
                            {"id": "t2", "state": "まったく別の文。" * 3, "question": "別の問い"}])
            os.makedirs(os.path.join(td, "data", "independent-bench"))
            ib.write_jsonl(os.path.join(td, "data", "independent-bench", "eval.jsonl"), rows)  # 自分自身は数えない
            idx = ib.existing_index(td, images=False)
            ov = ib.overlap_existing(rows, idx)
            self.assertEqual(ov["exact_text"], [rows[0]["id"]])
            self.assertGreaterEqual(ov["max_shared_shingle_frac"], 0.99)
            os.makedirs(os.path.join(td, "scripts"))
            with open(os.path.join(td, "scripts", "train_x.py"), "w") as fh:
                fh.write("DATA = 'data/independent-bench/v1/eval.jsonl'\n")
            self.assertEqual(ib.guard_scan(td), ["scripts/train_x.py"])

    def test_repo_code_does_not_reference_bench(self):
        self.assertEqual(ib.guard_scan(ROOT), [])


@unittest.skipUnless(HAVE_DRAW, "Pillow かヒラギノが無い")
class TestGenerated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.mkdtemp()
        cls.out = os.path.join(cls.td, "v1")
        ib.generate(cls.out, templates=small_templates(2), log=lambda *a: None)

    @classmethod
    def tearDownClass(cls):
        import shutil

        ib._chmod_tree(cls.td, writable=True)
        shutil.rmtree(cls.td)

    def test_manifest_and_checks(self):
        rows, man = ib.load_bench(self.out)
        self.assertEqual(ib.verify_manifest(self.out, rows, man), [])
        errs, warns, stats = ib.check_rows(rows, self.out, rerender_images=True)
        self.assertEqual(errs, [])
        for r in rows:
            if r["kind"] == "image":
                self.assertTrue(r["font"].startswith("ib_eval_fonts:"))
                self.assertTrue(r["heldout_template"])

    def test_image_pairs_identical_text(self):
        rows, _ = ib.load_bench(self.out)
        by = {}
        for r in rows:
            by.setdefault(r["pair_id"], []).append(r)
        for pid, (a, b) in by.items():
            if a["kind"] == "image":
                self.assertEqual((a["state"], a["q"]), (b["state"], b["q"]), pid)
                self.assertNotEqual(a["image_sha256"], b["image_sha256"], pid)

    def test_tamper_image_detected(self):
        rows, man = ib.load_bench(self.out)
        f = next(r for r in rows if r["kind"] == "image")["image_files"][0]
        fp = os.path.join(self.out, f)
        os.chmod(fp, 0o644)
        with open(fp, "ab") as fh:
            fh.write(b"x")
        try:
            self.assertTrue(any("画像" in e for e in ib.verify_manifest(self.out, rows, man)))
        finally:
            with open(fp, "rb+") as fh:
                data = fh.read()
                fh.seek(0)
                fh.write(data[:-1])
                fh.truncate()

    def test_refuses_overwrite_and_is_deterministic(self):
        with self.assertRaises(SystemExit):
            ib.generate(self.out, templates=small_templates(2), log=lambda *a: None)
        out2 = os.path.join(self.td, "elsewhere", "v1")
        _, m2 = ib.generate(out2, templates=small_templates(2), log=lambda *a: None)
        _, m1 = ib.load_bench(self.out)
        self.assertEqual(m1["digest"], m2["digest"])


@unittest.skipUnless(os.path.exists(os.path.join(ib.DEFAULT_OUT, "manifest.json")), "固定版がまだ無い")
class TestFrozen(unittest.TestCase):
    def test_frozen_matches_manifest(self):
        rows, man = ib.load_bench(ib.DEFAULT_OUT)
        self.assertEqual(ib.verify_manifest(ib.DEFAULT_OUT, rows, man), [])
        self.assertEqual(man["rows"], 1000)
        self.assertEqual(man["usage"], "final_eval_only")


if __name__ == "__main__":
    unittest.main()
