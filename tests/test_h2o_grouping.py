"""#4 の回帰テスト（オフライン。モデルも教材のダウンロードも要らない）。

- 問題族: id だけ違う同文、group_id だけ違う同文、鍵と group_id の鎖、公式 val なし、同 seed 再現、zero eligible
- best の選び方: 必須区分の欠け・文字正答率の低下・画像ペア正答率の低下を best にしない
- 再開の指紋: id が同じでも画像の中身・正解が変われば指紋が変わる

    python -m unittest tests/test_h2o_grouping.py   （.venv でも .venv-h2o でも動く）
"""
import json
import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import grouping, h2o_select  # noqa: E402


def r(i, state, gid=None, target=True, src="aqua"):
    return {"id": f"r{i}", "type": "choice", "state": state, "question": "q", "options": ["a", "b"],
            "group_id": gid, "target": [0.7, 0.3] if target else None, "gold": [1.0, 0.0], "source": src}


def raw(i, state, gid=None, src="aqua"):
    """prepare_data.build_splits に渡す SII の生の行。"""
    return {"id": f"raw{i}", "type": "choice", "state": state, "question": "q",
            "options": [{"key": "a", "desc": "A"}, {"key": "b", "desc": "B"}],
            "train_target": [0.7, 0.3], "gold_target": [1.0, 0.0], "source": src, "group_id": gid}


def load_prepare():
    import importlib.util

    spec = importlib.util.spec_from_file_location("prepare_data", os.path.join(ROOT, "scripts", "prepare_data.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestFamilies(unittest.TestCase):
    def test_same_text_different_id(self):
        f = grouping.families([r(1, "Same  TEXT"), r(2, "same text")])
        self.assertEqual(f[0], f[1])

    def test_same_text_different_group(self):
        f = grouping.families([r(1, "x", "g1"), r(2, "x", "g2"), r(3, "y", "g3")])
        self.assertEqual(f[0], f[1])
        self.assertNotEqual(f[0], f[2])

    def test_chain(self):
        # a と b は group、b と c は本文、c と d は group でつながる → 全部 1 族
        rows = [r(1, "a", "g1"), r(2, "b", "g1"), r(3, "b", "g2"), r(4, "c", "g2"), r(5, "z", "g9")]
        f = grouping.families(rows)
        self.assertEqual(len(set(f[:4])), 1)
        self.assertNotEqual(f[0], f[4])

    def test_take_is_family_closed_and_reproducible(self):
        rows = [r(i, f"s{i % 7}", f"g{i % 5}") for i in range(40)] + [r(100 + i, f"solo{i}") for i in range(30)]
        a1, b1 = grouping.take_families(rows, 10, seed=3)
        a2, b2 = grouping.take_families(list(reversed(rows)), 10, seed=3)
        self.assertEqual(sorted(x["id"] for x in a1), sorted(x["id"] for x in a2))
        self.assertEqual(grouping.overlaps({"a": a1, "b": b1}), [])

    def test_split_training_no_crossing(self):
        rows = [r(i, f"s{i % 9}", f"g{i % 4}") for i in range(60)] + [r(100 + i, f"t{i}") for i in range(80)]
        holdout = [r(900, "t3")]  # train の t3 と同文 → t3 の族は使わない
        sp = grouping.split_training(rows, [], dev_text_n=5, replay_n=10, dev_image_pairs=0, seed=0, holdout=holdout)
        self.assertEqual(sp["dropped_holdout"], 1)
        self.assertEqual(grouping.overlaps({"dev": sp["dev_text"], "replay": sp["replay"], "teacher": sp["teacher"],
                                            "holdout": holdout}), [])
        sp2 = grouping.split_training(rows, [], dev_text_n=5, replay_n=10, dev_image_pairs=0, seed=0, holdout=holdout)
        self.assertEqual([x["id"] for x in sp["dev_text"]], [x["id"] for x in sp2["dev_text"]])

    def test_zero_eligible_dev(self):
        rows = [r(i, f"s{i}", target=False) for i in range(5)]
        with self.assertRaises(ValueError):
            grouping.split_training(rows, [], dev_text_n=3, replay_n=0, dev_image_pairs=0, seed=0)

    def test_image_pairs_kept_together_and_dups_dropped(self):
        screens = []
        for p in range(6):
            for v in (0, 1):
                screens.append({"id": f"p{p}-{v}", "pair_id": f"p{p}", "images": [f"img{p}-{v}"]})
        screens[11]["images"] = ["img0-0"]  # 学習側に dev と同じ画像が入りうる
        sp = grouping.split_training([r(1, "x")], screens, dev_text_n=1, replay_n=0, dev_image_pairs=2, seed=0,
                                     image_key=lambda row: tuple(row["images"]))
        dev_p = {x["pair_id"] for x in sp["dev_image"]}
        self.assertTrue(all(sum(1 for x in sp["dev_image"] if x["pair_id"] == p) == 2 for p in dev_p))
        dk = {tuple(x["images"]) for x in sp["dev_image"]}
        self.assertFalse(any(tuple(x["images"]) in dk for x in sp["image"]))

    def test_v3_dev_screens_and_eval_families(self):
        def pair(pid, fam, img):
            return [{"id": f"{pid}-{v}", "pair_id": pid, "images": [f"{img}-{v}"], "family_keys": [fam],
                     "content_keys": [f"c-{img}-{v}"]} for v in (0, 1)]
        ev = pair("e0", "famE", "e")
        dev = pair("d0", "famD", "d") + pair("d1", "famE", "d1")  # d1 は eval と同じ族 → dev から外す
        train = pair("t0", "famT", "t") + pair("t1", "famD", "t1") + pair("t2", "famE", "t2") + pair("t3", "famX", "d")
        sp = grouping.split_training([r(1, "x")], train, dev_text_n=1, replay_n=0, dev_image_pairs=99, seed=0,
                                     image_key=lambda row: tuple(row["images"]), dev_screens=dev, holdout_screens=ev)
        self.assertEqual({x["pair_id"] for x in sp["dev_image"]}, {"d0"})
        self.assertEqual({x["pair_id"] for x in sp["image"]}, {"t0"})  # t1: dev と族、t2: eval と族、t3: dev と同じ画像
        self.assertEqual(sp["dropped_dev_image_dup"], 2)
        self.assertEqual(sp["dropped_image_dup"], 6)


class TestPrepareFamilies(unittest.TestCase):
    def setUp(self):
        self.pd = load_prepare()
        self.lic = json.load(open(os.path.join(ROOT, "licenses.json"), encoding="utf-8"))["sources"]
        self.ev = {"test": [{"id": "e0", "type": "choice", "state": "eval only", "question": "q",
                             "options": ["a", "b"], "gold_target": [1, 0]}]}
        self.quiet = lambda *a, **k: None

    def test_same_text_other_group_not_split_by_kl_holdout(self):
        tr = {"train": [raw(1, "twin", "g1"), raw(2, "twin", "g2")] + [raw(10 + i, f"other {i}") for i in range(10)],
              "validation": [raw(50, "official val")]}
        train, val, _j, man = self.pd.build_splits(tr, self.ev, self.lic, "strict", log=self.quiet, kl_holdout=1)
        val_kl = man["_val_kl"]
        self.assertEqual(grouping.overlaps({"train": train, "val": val, "val_kl": val_kl}), [])

    def test_official_val_family_removed_from_train(self):
        tr = {"train": [raw(1, "shared", "g1"), raw(2, "x", "g1")] + [raw(10 + i, f"o{i}") for i in range(5)],
              "validation": [raw(50, "SHARED")]}
        train, val, _j, _m = self.pd.build_splits(tr, self.ev, self.lic, "strict", log=self.quiet, kl_holdout=0)
        self.assertEqual(len(val), 1)
        self.assertNotIn("raw1", {x["id"].split("-")[-1] for x in train})
        self.assertEqual(grouping.overlaps({"train": train, "val": val}), [])

    def test_no_official_val_big_family(self):
        big = [raw(i, f"variant {i}", "G") for i in range(2001)]
        tr = {"train": big + [raw(5000 + i, f"solo {i}") for i in range(10)]}
        train, val, _j, man = self.pd.build_splits(tr, self.ev, self.lic, "strict", log=self.quiet, kl_holdout=0)
        self.assertEqual(grouping.overlaps({"train": train, "val": val}), [])
        self.assertTrue(val)
        self.assertEqual(len(train), 2001)  # 大きな族はまるごと train に残る

    def test_same_seed_same_split(self):
        tr = {"train": [raw(i, f"s{i}", f"g{i // 3}") for i in range(300)]}
        a = self.pd.build_splits(tr, self.ev, self.lic, "strict", log=self.quiet, kl_holdout=20)
        b = self.pd.build_splits(tr, self.ev, self.lic, "strict", log=self.quiet, kl_holdout=20)
        self.assertEqual([x["id"] for x in a[1]], [x["id"] for x in b[1]])
        self.assertEqual([x["id"] for x in a[3]["_val_kl"]], [x["id"] for x in b[3]["_val_kl"]])

    def test_zero_eligible_raises(self):
        tr = {"train": [raw(i, f"v{i}", "ONE") for i in range(10)]}  # 1 族しかない → val を作れない
        with self.assertRaises(ValueError):
            self.pd.build_splits(tr, self.ev, self.lic, "strict", log=self.quiet, kl_holdout=0)


def recs(text_ok, ja_ok, img_ok):
    """dev の結果を作る。*_ok は行ごとの正誤。画像は 2 問で 1 組。"""
    out = []
    for i, ok in enumerate(text_ok):
        out.append({"row": {"id": f"t{i}", "state": "english", "question": "q", "gold": [1, 0], "target": [0.8, 0.2]},
                    "p": [0.9, 0.1] if ok else [0.1, 0.9]})
    for i, ok in enumerate(ja_ok):
        out.append({"row": {"id": f"j{i}", "state": "日本語のメール", "question": "q", "gold": [1, 0]},
                    "p": [0.9, 0.1] if ok else [0.1, 0.9]})
    for i, ok in enumerate(img_ok):
        out.append({"row": {"id": f"i{i}", "images": ["x.png"], "pair_id": f"p{i // 2}", "gold": [1, 0]},
                    "p": [0.9, 0.1] if ok else [0.1, 0.9]})
    return out


class TestBestSelection(unittest.TestCase):
    def setUp(self):
        self.base = h2o_select.dev_metrics(recs([True] * 99 + [False], [True] * 4, [True] * 100))

    def test_text_drop_rejected_even_if_kl_better(self):
        cand = h2o_select.dev_metrics(recs([True] * 30 + [False] * 70, [True] * 4, [True] * 100))
        ok, why = h2o_select.eligible(self.base, cand)
        self.assertFalse(ok)
        self.assertTrue(any("text" in w for w in why))

    def test_pair_drop_rejected(self):
        cand = h2o_select.dev_metrics(recs([True] * 99 + [False], [True] * 4, [True] * 99 + [False]))
        ok, why = h2o_select.eligible(self.base, cand)
        self.assertFalse(ok)
        self.assertTrue(any("ペア" in w or "image" in w for w in why))

    def test_missing_required_category(self):
        cand = h2o_select.dev_metrics(recs([True] * 99 + [False], [], [True] * 100))
        ok, why = h2o_select.eligible(self.base, cand)
        self.assertFalse(ok)
        self.assertTrue(any("text_ja" in w for w in why))

    def test_equal_or_better_accepted(self):
        cand = h2o_select.dev_metrics(recs([True] * 100, [True] * 4, [True] * 100))
        self.assertTrue(h2o_select.eligible(self.base, cand)[0])

    def test_base_missing_required_holds_best(self):
        base = h2o_select.dev_metrics(recs([True] * 10, [], [True] * 10))
        self.assertEqual(h2o_select.missing_required(base), ["text_ja"])
        cand = h2o_select.dev_metrics(recs([True] * 10, [], [True] * 10))
        ok, why = h2o_select.eligible(base, cand)
        self.assertFalse(ok)
        self.assertTrue(any("保留" in w for w in why))

    def test_categories(self):
        self.assertEqual(set(self.base["correct"]), {"text", "text_ja", "image"})
        self.assertEqual(len(self.base["pairs"]), 50)


class TestFingerprint(unittest.TestCase):
    def test_same_id_changed_image_or_gold(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.png")
            open(p, "wb").write(b"one")
            row = {"id": "train-00001-x-0", "q": {"type": "noul"}, "images": [p], "gold": [1.0, 0.0]}
            f1 = h2o_select.item_fingerprint(row)
            open(p, "wb").write(b"two!")
            os.utime(p, ns=(1, 1))
            f2 = h2o_select.item_fingerprint(row)
            f3 = h2o_select.item_fingerprint(dict(row, gold=[0.0, 1.0]))
            self.assertNotEqual(f1, f2)
            self.assertNotEqual(f2, f3)

    def test_option_order_changes_fingerprint(self):
        a = r(1, "x")
        b = dict(a, options=["b", "a"])
        self.assertNotEqual(h2o_select.item_fingerprint(a), h2o_select.item_fingerprint(b))

    def test_criteria_order_changes_fingerprint(self):
        a = {"id": "x", "q": {"type": "choice", "criteria": {"left": "左", "right": "右"}}, "gold": [1.0, 0.0]}
        b = {"id": "x", "q": {"type": "choice", "criteria": {"right": "右", "left": "左"}}, "gold": [1.0, 0.0]}
        self.assertNotEqual(h2o_select.item_fingerprint(a), h2o_select.item_fingerprint(b))
        self.assertEqual(h2o_select.item_fingerprint(a), h2o_select.item_fingerprint(json.loads(json.dumps(a))))

    def test_weights_checked_by_content(self):
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, "model.safetensors")
            open(w, "wb").write(b"AAAA")
            open(os.path.join(d, "config.json"), "w").write("{}")
            st = os.stat(w)
            f1 = h2o_select.model_fingerprint(d, {}, 100)
            open(w, "wb").write(b"BBBB")  # 大きさも時刻も同じにそろえる
            os.utime(w, ns=(st.st_atime_ns, st.st_mtime_ns))
            h2o_select.file_sha256.__defaults__[0].clear()  # 同じプロセスの読み直しの覚えを消す（別プロセスの再開と同じ）
            f2 = h2o_select.model_fingerprint(d, {}, 100)
            self.assertNotEqual(f1, f2)
            self.assertNotEqual(f2, h2o_select.model_fingerprint(d, {}, 101))


class TestTeacherFilter(unittest.TestCase):
    def chk(self, **kw):
        row = {"type": "choice", "target": [0.6, 0.4], "gold": [1.0, 0.0]}
        row.update(kw)
        return h2o_select.teacher_check(row)

    def test_onehot(self):
        self.assertEqual(self.chk(), (True, "agree"))
        self.assertEqual(self.chk(gold=[0.0, 1.0]), (False, "disagree"))
        self.assertEqual(self.chk(target=[0.5, 0.5]), (False, "tie"))
        self.assertEqual(self.chk(gold=None), (True, "no_gold"))

    def test_soft(self):
        self.assertEqual(self.chk(type="noul", gold=[0.6, 0.4], target=[0.1, 0.9]), (True, "soft_ambiguous"))
        self.assertEqual(self.chk(type="noul", gold=[0.9, 0.1], target=[0.1, 0.9]), (False, "soft_disagree"))
        self.assertEqual(self.chk(type="noul", gold=[0.9, 0.1], target=[0.8, 0.2]), (True, "soft_agree"))

    def test_score_uses_order(self):
        g = [0.0, 0.0, 1.0, 0.0]
        self.assertEqual(self.chk(type="score", gold=g, target=[0.0, 0.3, 0.4, 0.3]), (True, "score_agree"))
        self.assertEqual(self.chk(type="score", gold=g, target=[0.7, 0.3, 0.0, 0.0]), (False, "score_far"))

    def test_filter_counts(self):
        rows = [dict(r(i, f"s{i}"), target=[0.7, 0.3] if i % 3 else [0.2, 0.8]) for i in range(9)]
        keep, held, st = h2o_select.filter_teacher(rows)
        self.assertEqual((len(keep), len(held), st["held"]), (6, 3, 3))
        self.assertEqual(st["reason"]["choice:disagree"], 3)
        self.assertTrue(all(h["reason"] == "disagree" for h in held))


class TestDevMetricsMatchEval(unittest.TestCase):
    """best 選び（h2o_select）の正誤・NLL・KL が、評価（h2o_eval）と同じ規則で数えられること。"""

    def img(self, p, gold, i=0):
        return {"row": {"id": f"i{i}", "images": ["x.png"], "pair_id": f"p{i // 2}", "gold": gold}, "p": p}

    def test_tie_counts_as_wrong(self):
        from jevdistill.h2o_eval import correct

        m = h2o_select.dev_metrics([self.img([0.5, 0.5], [1, 0])])
        self.assertFalse(m["correct"]["image"]["i0"])
        self.assertFalse(correct([0.5, 0.5], [1, 0]))
        # 同率で先頭の選択肢に寄せた候補は、全問正解の基準に対して best にならない
        base = h2o_select.dev_metrics(recs([True] * 10, [True] * 4, [True] * 10))
        tied = recs([True] * 10, [True] * 4, [True] * 10)
        for r in tied:
            if r["row"].get("images"):
                r["p"] = [0.5, 0.5]
        ok, why = h2o_select.eligible(base, h2o_select.dev_metrics(tied))
        self.assertFalse(ok)
        self.assertTrue(any("image" in w for w in why))

    def test_correct_agrees_with_eval_on_many_vectors(self):
        import random

        from jevdistill.h2o_eval import correct

        rng = random.Random(0)
        recs_ = []
        for i in range(500):
            n = rng.randint(2, 5)
            p = [rng.choice((0.1, 0.2, 0.3)) for _ in range(n)]  # 同率が頻繁に出る値
            s = sum(p)
            p = [x / s for x in p]
            g = [0.0] * n
            g[rng.randrange(n)] = 1.0
            recs_.append(self.img(p, g, i))
        m = h2o_select.dev_metrics(recs_)
        self.assertEqual([m["correct"]["image"][r["row"]["id"]] for r in recs_],
                         [correct(r["p"], r["row"]["gold"]) for r in recs_])

    def test_soft_gold_image_nll_matches_eval(self):
        from jevdistill.h2o_eval import _metrics

        p, g = [0.99, 0.01], [0.6, 0.4]
        nll = h2o_select.dev_metrics([self.img(p, g)])["img_nll"]
        self.assertAlmostEqual(nll, _metrics([p], [g])["nll"], places=12)
        self.assertGreater(nll, 1.8)  # 以前の -log(p·g) では 0.514 で「改善」に見えた

    def test_onehot_image_nll_unchanged(self):
        nll = h2o_select.dev_metrics([self.img([0.8, 0.2], [1, 0]), self.img([0.3, 0.7], [0, 1], 1)])["img_nll"]
        self.assertAlmostEqual(nll, -(math.log(0.8) + math.log(0.7)) / 2, places=12)

    def test_text_kl_matches_eval(self):
        from jevdistill.h2o_eval import _kl

        r = {"row": {"id": "t0", "state": "english", "question": "q", "gold": [1, 0], "target": [3, 1]},
             "p": [0.6, 0.4]}
        self.assertAlmostEqual(h2o_select.dev_metrics([r])["text_kl"], _kl([3, 1], [0.6, 0.4]), places=12)


if __name__ == "__main__":
    unittest.main()
