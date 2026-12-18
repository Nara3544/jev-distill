"""lora-synth（H2O 専門 LoRA 向けのローカル教材の自動生成）のテスト。オフライン・CPU だけ。一時フォルダにだけ書く。

    .venv-h2o/bin/python -m unittest tests/test_lora_synth.py

文字の分野は標準ライブラリだけで動く。画像の分野は Pillow とヒラギノが要る（無ければ飛ばす）。
本番の shim で問いが作れるかのテストは models/h2o-lightning-4b-8bit が要る（無ければ飛ばす。重みは読まない）。
"""
import copy
import datetime as dt
import importlib.util
import json
import os
import random
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import synth_core as core  # noqa: E402
from jevdistill import synth_score as sc  # noqa: E402
from jevdistill import synth_text as st  # noqa: E402

TEXT = ["ja_business", "deadline", "safety"]
HAVE_PIL = importlib.util.find_spec("PIL") is not None
HAVE_FONTS = all(os.path.exists(os.path.join("/System/Library/Fonts", f)) for f in core.FONTS_TRAIN + core.FONTS_HELDOUT)
HAVE_MODEL = os.path.exists(os.path.join(ROOT, "models", "h2o-lightning-4b-8bit", "h2o_lightning_shim.py"))


def build(tmp, name, rows, domains=TEXT, eval_pairs=2, dev_pairs=1, seed=5, templates=None):
    core.load_templates(domains)
    plan = core.plan_pairs(domains, rows, eval_pairs, dev_pairs, templates)
    out = os.path.join(tmp, name)
    by, man, _ = core.build_dataset(out, plan, seed)
    return out, by, man


class TestTruthRules(unittest.TestCase):
    """正解を決めるルールの関数（文章とは独立）。"""

    def test_business_days_skip_weekend(self):
        fri = dt.date(2027, 3, 5)  # 金曜
        self.assertEqual(fri.weekday(), 4)
        self.assertEqual(st.biz_back(fri, 3), dt.date(2027, 3, 2))  # 火曜
        mon = dt.date(2027, 3, 8)
        self.assertEqual(st.biz_back(mon, 1), dt.date(2027, 3, 5))  # 土日をとばして金曜
        self.assertEqual(st.biz_back(mon, 2), dt.date(2027, 3, 4))

    def test_deadline_inclusive(self):
        sh = {"deadline": "2027-03-05T17:00"}
        self.assertTrue(st._dl_truth({"submitted": "2027-03-05T17:00"}, sh))  # 「まで」はその時刻を含む
        self.assertFalse(st._dl_truth({"submitted": "2027-03-05T17:01"}, sh))

    def test_threshold_relations(self):
        self.assertTrue(st._th_need(100, 100, "ijou"))
        self.assertFalse(st._th_need(100, 100, "koeru"))
        self.assertTrue(st._th_need(101, 100, "koeru"))
        self.assertTrue(st._th_need(100, 100, "miman"))  # 未満なら不要 → ちょうどは必要
        self.assertFalse(st._th_need(99, 100, "miman"))

    def test_lookalike_never_internal(self):
        r = random.Random(0)
        for d in st.OWN_DOMAINS:
            for _ in range(20):
                la = st.lookalike(d, r)
                self.assertNotEqual(la, d)
                sh = {"own": d, "secret_files": ["x"]}
                self.assertFalse(st._ext_truth({"to": f"a@{la}", "file": "x"}, sh))
                self.assertTrue(st._ext_truth({"to": f"a@{d}", "file": "x"}, sh))

    def test_negation_forms(self):
        truth = {k: v[1] for k, v in st.NEG_FORMS.items()}
        for a, b in st.NEG_FORM_PAIRS:  # 組の 2 つは必ず答えが反対
            self.assertNotEqual(truth[a], truth[b])
        self.assertTrue(truth["fuyou_nai"])  # 二重否定
        self.assertTrue(truth["wasure"])  # 「〜しないで」を含むが、する必要がある


class TestTextGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out, cls.by, cls.man = build(cls.tmp.name, "a", {"ja_business": 40, "deadline": 40, "safety": 40})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_checks_pass(self):
        rep = core.check_rows(self.by)
        self.assertEqual(rep["errors"], [])
        self.assertEqual(self.man["checks"]["errors"], 0)

    def test_format_is_common_schema(self):
        for r in self.by["train"]:
            self.assertEqual(r["source"], core.SOURCE)
            self.assertEqual(r["group_id"], r["family"])
            self.assertIsNone(r["target"])  # 教師確率は生成時に入れない
            self.assertEqual(r["label_source"], "rule")
            if r["type"] == "noul":
                self.assertEqual(r["options"], ["true", "false"])
            else:
                self.assertEqual(len(r["option_keys"]), len(r["options"]))
            self.assertAlmostEqual(sum(r["rule_soft"]), 1.0)
            self.assertEqual(r["rule_soft"].index(max(r["rule_soft"])), r["gold"].index(1.0))

    def test_families_disjoint_and_pairs_contrast(self):
        owner = {}
        for s, rows in self.by.items():
            for r in rows:
                self.assertEqual(owner.setdefault(r["family"], s), s)
        pairs = {}
        for r in self.by["train"]:
            pairs.setdefault(r["pair_id"], []).append(r)
        for rs in pairs.values():
            a, b = rs
            self.assertNotEqual(a["gold"], b["gold"])
            self.assertEqual(a["question"], b["question"])
            self.assertNotEqual(a["state"], b["state"])

    def test_same_seed_same_bytes(self):
        with tempfile.TemporaryDirectory() as t2:
            out2, _by, man2 = build(t2, "b", {"ja_business": 40, "deadline": 40, "safety": 40})
            self.assertEqual(man2["jsonl_sha256"], self.man["jsonl_sha256"])

    def test_eval_fixed_against_train_size_and_domains(self):
        with tempfile.TemporaryDirectory() as t2:
            _o, _b, man2 = build(t2, "c", {"ja_business": 80, "deadline": 10, "safety": 0})
            self.assertEqual(man2["jsonl_sha256"]["eval"], self.man["jsonl_sha256"]["eval"])
            self.assertEqual(man2["jsonl_sha256"]["dev"], self.man["jsonl_sha256"]["dev"])
            self.assertNotEqual(man2["jsonl_sha256"]["train"], self.man["jsonl_sha256"]["train"])
            # 分野を減らしても、残った分野の eval は同じ行
            _o, by3, _m = build(t2, "d", {"deadline": 10}, domains=["deadline"])
            dl = [json.dumps(r, sort_keys=True) for r in self.by["eval"] if r["domain"] == "deadline"]
            self.assertEqual(dl, [json.dumps(r, sort_keys=True) for r in by3["eval"]])

    def test_check_detects_tampering(self):
        by = copy.deepcopy(self.by)
        r = by["train"][0]
        r["gold"] = list(reversed(r["gold"]))
        self.assertTrue(any("ルールから計算した正解" in e for e in core.check_rows(by)["errors"]))
        by = copy.deepcopy(self.by)
        by["train"].append(dict(by["train"][0], id="dup-x"))
        errs = core.check_rows(by)["errors"]
        self.assertTrue(any("内容の重複" in e or "組が 2 問でない" in e for e in errs))
        by = copy.deepcopy(self.by)
        mv = [r for r in by["eval"] if r["pair_id"] == by["eval"][0]["pair_id"]]
        for r in mv:
            r2 = dict(r, split="train", id=r["id"] + "-leak", pair_id=r["pair_id"] + "-leak")
            by["train"].append(r2)
        self.assertTrue(any("をまたぐ" in e for e in core.check_rows(by)["errors"]))
        by = copy.deepcopy(self.by)
        by["train"][0]["target"] = [0.5, 0.5][: len(by["train"][0]["gold"])]
        self.assertTrue(any("target_kind" in e for e in core.check_rows(by)["errors"]))

    def test_choice_position_balanced(self):
        with tempfile.TemporaryDirectory() as t2:
            _o, by, _m = build(t2, "e", {"ja_business": 400}, domains=["ja_business"],
                               templates={"jb_route_choice"})
            pos = [r["gold"].index(1.0) for r in by["train"]]
            for k in range(4):
                self.assertLess(abs(pos.count(k) / len(pos) - 0.25), 0.1)

    def test_scoring_and_remedial(self):
        perfect = {r["id"]: {"p": r["gold"]} for v in self.by.values() for r in v}
        rep, per = sc.score(self.by, perfect)
        self.assertEqual(rep["train"]["acc"], 1.0)
        self.assertEqual(rep["eval"]["pair_acc"], 1.0)
        self.assertEqual(sc.mistakes(per), [])
        # 先頭の選択肢を 0.9 で選ぶ決定則 → 半分くらい誤答・過信
        base = {p["id"]: {"p": p["p"]} for p in sc.baseline_predictions(self.by, "first")}
        rep, per = sc.score(self.by, base, overconf=0.8)
        self.assertLess(rep["train"]["acc"], 0.75)
        self.assertGreater(rep["train"]["overconfident"], 0)
        self.assertEqual(rep["train"]["pair_acc"], 0.0)  # 対照ペアの正解は違うので、同じ位置を選ぶ決定則は両方当たらない
        # 予測が無い問いは誤答
        rep, _ = sc.score(self.by, {})
        self.assertEqual(rep["eval"]["acc"], 0.0)
        self.assertEqual(rep["eval"]["missing"], rep["eval"]["n"])
        # 答えだけの予測
        ans = {}
        for r in self.by["train"]:
            k = r["gold"].index(1.0)
            ans[r["id"]] = {"answer": ("true" if k == 0 else "false") if r["type"] == "noul" else r["option_keys"][k]}
        rep, _ = sc.score({"train": self.by["train"]}, ans)
        self.assertEqual(rep["train"]["acc"], 1.0)

        mist = sc.mistakes(per)[:6]
        out = os.path.join(self.tmp.name, "rem")
        rows, man = sc.make_remedial(self.out, mist, out, 5, per_item=2)
        self.assertGreater(len(rows), 0)
        src = {r["id"]: r for r in self.by["train"]}
        evdev = {k for s in ("eval", "dev") for r in self.by[s] for k in r["family_keys"]}
        allk = {k for v in self.by.values() for r in v for k in r["content_keys"]}
        for r in rows:
            s = src[r["remedial_of"]]
            self.assertEqual((r["template"], r["family"], r["split"]), (s["template"], s["family"], "train"))
            for k, v in s["rule"]["structure"].items():
                self.assertEqual(r["rule"]["structure"].get(k), v)
            self.assertFalse(set(r["family_keys"]) & evdev)
            self.assertFalse(set(r["content_keys"]) & allk)
        self.assertEqual(core.check_rows({"train": rows})["errors"], [])
        # 同じ乱数なら同じ類題
        rows2, _ = sc.make_remedial(self.out, mist, os.path.join(self.tmp.name, "rem2"), 5, per_item=2)
        self.assertEqual(rows2, rows)
        # eval の行からは作らない
        with self.assertRaises(ValueError):
            sc.make_remedial(self.out, [{"id": self.by["eval"][0]["id"]}], os.path.join(self.tmp.name, "rem3"), 5)

    def test_export_and_training_split(self):
        out = os.path.join(self.tmp.name, "exp")
        man = sc.export(self.out, out, text_target="rule_soft")
        self.assertEqual(man["files"]["text_train.jsonl"]["synth"], len(self.by["train"]))
        rows = core.read_jsonl(os.path.join(out, "text_train.jsonl"))
        for r in rows:
            self.assertEqual(r["target_kind"], "rule_soft")
            self.assertEqual(r["target"], r["rule_soft"])
        lic = json.load(open(os.path.join(out, "licenses.json"), encoding="utf-8"))
        self.assertEqual(lic["sources"][core.SOURCE]["tier"], "ok")
        # 元の licenses.json は変えない
        self.assertNotIn(core.SOURCE, json.load(open(os.path.join(ROOT, "licenses.json"), encoding="utf-8"))["sources"])
        comp = sc.training_compat(out, dev_text_n=10, replay_n=10)
        self.assertGreater(comp["teacher"], 0)
        self.assertEqual(comp["teacher_held"], 0)  # rule_soft は正解と一致するので保留されない
        with self.assertRaises(FileExistsError):
            sc.export(self.out, out)

    @unittest.skipUnless(HAVE_MODEL, "models/h2o-lightning-4b-8bit が無い")
    def test_prompt_compat_with_production_shim(self):
        res = sc.prompt_compat(self.by["eval"][:40])
        self.assertEqual(res["bad"], [])

    def test_predict_rows_with_fake_student(self):
        class Fake:
            def prepare(self, row):
                n = len(row["gold"])
                return {"perm": list(range(n)), "n_tokens": 10, "names": [str(i) for i in range(n)], "label_key": tuple(range(n)),
                        "ids": [1, 2, 3], "gold": row["gold"]}

            def predict(self, prep, use_vision_cache=False):
                return list(prep["gold"])

        out = sc.predict_rows(Fake(), self.by["eval"][:6])
        self.assertEqual([o["id"] for o in out], [r["id"] for r in self.by["eval"][:6]])
        rep, _ = sc.score({"eval": self.by["eval"][:6]}, {o["id"]: {"p": o["p"]} for o in out})
        self.assertEqual(rep["eval"]["acc"], 1.0)


@unittest.skipUnless(HAVE_PIL and HAVE_FONTS, "Pillow かヒラギノが無い")
class TestImageGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.doms = ["screen", "action", "state_change"]
        cls.out, cls.by, cls.man = build(cls.tmp.name, "img", {"screen": 8, "action": 4, "state_change": 6},
                                         domains=cls.doms, eval_pairs=2, dev_pairs=1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_checks_and_contrast(self):
        self.assertEqual(core.check_rows(self.by)["errors"], [])
        pairs = {}
        for r in self.by["train"] + self.by["eval"]:
            pairs.setdefault(r["pair_id"], []).append(r)
        for a, b in pairs.values():
            self.assertEqual((a["state"], a["q"]), (b["state"], b["q"]))  # 文字は同じ → 文字だけでは当てられない
            self.assertNotEqual(a["image_sha256"], b["image_sha256"])
            self.assertNotEqual(a["gold"], b["gold"])
            for p in a["images"] + b["images"]:
                self.assertTrue(os.path.exists(core.resolve(p)))

    def test_screens_v3_compatible_fields(self):
        for r in self.by["eval"]:
            for k in ("images", "state", "q", "type", "gold", "pair_id", "family_keys", "content_keys", "font",
                      "heldout_template", "eval_tags"):
                self.assertIn(k, r)
            self.assertEqual(r["q"]["type"], r["type"])
            if r["type"] == "choice":
                self.assertEqual(len(r["q"]["criteria"]), len(r["gold"]))
        fonts = {r["font"] for r in self.by["eval"]}
        self.assertIn("ヒラギノ丸ゴ ProN W4.ttc", fonts)  # eval の半分は未見の書体
        self.assertEqual({r["font"] for r in self.by["train"]}, {"train_fonts"})

    def test_two_image_rows_share_before(self):
        rows = [r for r in self.by["train"] if r["domain"] == "state_change"]
        self.assertTrue(rows)
        for r in rows:
            self.assertEqual(len(r["images"]), 2)
        pairs = {}
        for r in rows:
            pairs.setdefault(r["pair_id"], []).append(r)
        for a, b in pairs.values():
            self.assertEqual(a["image_sha256"][0], b["image_sha256"][0])  # 操作の前は同じ
            self.assertNotEqual(a["image_sha256"][1], b["image_sha256"][1])

    def test_eval_images_fixed(self):
        with tempfile.TemporaryDirectory() as t2:
            # train の数も出力先の名前も違う
            _o, _b, man2 = build(t2, "img-other-place", {"screen": 16, "action": 0, "state_change": 2}, domains=self.doms,
                                 eval_pairs=2, dev_pairs=1)
            self.assertEqual(man2["eval_lock"]["rows_sha256"], self.man["eval_lock"]["rows_sha256"])
            self.assertEqual(man2["eval_lock"]["images_sha256"], self.man["eval_lock"]["images_sha256"])

    def test_progress_near_complete_truth(self):
        t = core.TEMPLATES["sc_progress_count"]
        self.assertTrue(t.truth({"done": 100}, {"total": 100}))
        self.assertFalse(t.truth({"done": 99}, {"total": 100}))
        a = core.TEMPLATES["ac_status_action"]
        self.assertEqual(a.truth({"phase": "running"}, {}), "wait")
        self.assertEqual(a.truth({"phase": "done"}, {}), "next")
        self.assertEqual(a.truth({"phase": "failed", "error": "network", "attempt": 2, "max_attempts": 3}, {}), "retry")
        self.assertEqual(a.truth({"phase": "failed", "error": "network", "attempt": 3, "max_attempts": 3}, {}), "escalate")
        self.assertEqual(a.truth({"phase": "failed", "error": "permission", "attempt": 1, "max_attempts": 3}, {}), "escalate")


if __name__ == "__main__":
    unittest.main()
