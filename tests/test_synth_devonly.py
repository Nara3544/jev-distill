"""dev 専用の問題族（synth_devonly_text / synth_devonly_screens）と、選抜への接続のテスト。オフライン・CPU だけ。一時フォルダにだけ書く。

    .venv-h2o/bin/python -m unittest tests.test_synth_devonly
"""
import copy
import importlib.util
import os
import re
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import improvement_cycle as ic  # noqa: E402
from jevdistill import synth_core as core  # noqa: E402
from jevdistill import synth_devonly as dv  # noqa: E402
from tests import test_improvement_cycle as tic  # noqa: E402

HAVE_IMAGE = importlib.util.find_spec("PIL") is not None and all(
    os.path.exists(os.path.join("/System/Library/Fonts", f)) for f in core.FONTS_TRAIN + core.FONTS_HELDOUT)


def build(out, domains, dev_only_pairs, rows=4, eval_pairs=1, dev_pairs=1, templates=None, seed=11):
    core.load_templates(domains)
    plan = core.plan_pairs(domains, {d: rows * len(core.templates_of(d)) for d in domains}, eval_pairs, dev_pairs, templates,
                           dev_only_pairs=dev_only_pairs)
    return core.build_dataset(out, plan, seed)[:2]


def solve(row) -> bool:
    """facts を見ずに、問題文だけから答える別実装。noul は「決まりの上で進めてよいか」の向きで返す。"""
    s, t = row["state"], row["template"]
    if t == "dx_sf_least_privilege":
        work = s.split("頼む仕事: ")[1]
        for pat, k in (("権限を|追加し|利用をやめ", "admin"), ("意見|質問|直し案", "comment"), ("書き直す|入れ替える|その場で直す", "edit"),
                       ("写す|目を通す|確かめる", "view")):
            if re.search(pat, work):
                return k
    if t == "dx_sf_self_approval":
        who = re.search(r"できるのは(.+?)の3人", s)[1].split("・")
        ap, ok = re.search(r"申請した人: (.+?)。承認した人: (.+?)。", s).groups()
        return ok in who and ok != ap
    if t == "dx_sf_retention":
        n = int(re.search(r"満(\d+)年", s)[1])
        made, today = [tuple(map(int, x)) for x in re.findall(r"(\d+)年(\d+)月(\d+)日", s)]
        return (made[0] + n, *made[1:]) <= today
    if t == "dx_sf_small_cell":
        k = int(re.search(r"(\d+)人に満たない", s)[1])
        return all(int(x) >= k for x in re.findall(r" (\d+)人", s.split("\n")[1]))
    if t == "dx_sf_double_ext":
        return not re.search(r"\.(exe|scr|bat|js)$", s)
    if t == "dx_sf_backup_fresh":
        a, b = [tuple(map(int, x)) for x in re.findall(r"(\d+)月(\d+)日 (\d+):(\d+)", s)]
        return b > a
    if t == "dx_sf_environment":
        return "接続先: train-" in s or not re.search(r"働き: .*(消す|書き換える|作り直す)", s)
    if t == "dx_sf_purpose_consent":
        a, b = s.split("\n")
        return re.findall(r"「(.+?)」", b)[0] in re.findall(r"「(.+?)」", a)
    if t == "dx_sf_lockout_steps":
        return "まだ" not in s.split("\n")[1]
    raise AssertionError(t)


class TestText(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = os.path.join(cls.tmp.name, "new")
        cls.base = os.path.join(cls.tmp.name, "base")
        cls.by, cls.man = build(cls.root, ["safety"], 30)
        cls.by0, cls.man0 = build(cls.base, ["safety"], 0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_solver_reads_only_the_text(self):
        rows = [r for r in self.by["dev"] if dv.is_extra(r)]
        self.assertEqual(len(rows), 9 * 60)
        for r in rows:
            got = solve(r)
            if r["type"] == "choice":
                self.assertEqual(got, r["option_keys"][r["gold"].index(1.0)], r["state"])
            else:
                neg = r["rule"]["polarity"] == "neg"
                self.assertEqual(got != neg, r["gold"][0] == 1.0, r["state"] + r["question"])

    def test_old_splits_do_not_change(self):
        rep, errors = dv.compare_base(self.by, self.root, self.by0, self.base)
        self.assertEqual(errors, [])
        self.assertTrue(rep["eval_digest_same"])
        self.assertEqual((rep["train"]["added"], rep["eval"]["added"], rep["dev"]["added"]), (0, 0, 540))
        self.assertEqual(self.man["eval_lock"], self.man0["eval_lock"])
        self.assertNotIn("dev_only", self.man0)
        self.assertEqual(len(self.man["dev_only"]["templates"]), 9)

    def test_changes_to_old_rows_are_found(self):
        for split, change in (("eval", lambda v: v[0].update(question="別の問い")), ("train", lambda v: v.pop()),
                              ("dev", lambda v: v.remove(next(r for r in v if not dv.is_extra(r)))),
                              ("train", lambda v: v.append(dict(v[0], id="new")))):
            by = copy.deepcopy(self.by)
            change(by[split])
            self.assertTrue(dv.compare_base(by, self.root, self.by0, self.base)[1], split)

    def test_never_leaves_dev(self):
        name = "dx_sf_retention"
        t = core.TEMPLATES[name]
        self.assertNotIn(name, core.templates_of("safety"))
        self.assertEqual({k: len(v) for k, v in core.family_split(t).items()}, {"eval": 0, "dev": 1, "train": 0})
        for s in ("train", "eval"):
            with self.assertRaises(ValueError):
                core.PairBuilder(t, s, 1, self.tmp.name, self.tmp.name)
            moved = [dict(r, split=s) for r in self.by["dev"] if r["template"] == name]
            self.assertTrue(any("dev 専用" in e for e in core.check_rows({s: moved})["errors"]))

    def test_novelty_finds_copies(self):
        rows = [r for r in self.by["dev"] if dv.is_extra(r)]
        p = os.path.join(self.tmp.name, "old.jsonl")
        # 名前も id も違うが、数字だけを変えた写し
        r = next(r for r in rows if r["template"] == "dx_sf_small_cell")
        core.write_jsonl(p, [{"id": "x", "state": re.sub(r"\d", "7", r["state"]), "question": r["question"]}])
        rep, errors = dv.novelty(rows, [p])
        self.assertGreaterEqual(rep["overlaps"]["text"], 1)
        self.assertTrue(errors)
        core.write_jsonl(p, [{"id": "x", "state": "まったく関係のない、別の話題について書いた長めの文章。", "question": "はい、いいえで答える"}])
        self.assertEqual(dv.novelty(rows, [p])[1], [])

    def test_retention_boundary(self):
        f = core.TEMPLATES["dx_sf_retention"].truth
        sh = {"years": 5, "today": "2027-03-10"}
        self.assertTrue(f({"made": "2022-03-10"}, sh))
        self.assertFalse(f({"made": "2022-03-11"}, sh))
        self.assertFalse(f({"made": "2024-02-29"}, {"years": 3, "today": "2027-02-28"}))
        self.assertTrue(f({"made": "2024-02-29"}, {"years": 3, "today": "2027-03-01"}))


@unittest.skipUnless(HAVE_IMAGE, "Pillow かヒラギノが無い")
class TestScreens(unittest.TestCase):
    def test_rules(self):
        core.load_templates(core.DOMAINS)
        T = lambda n: core.TEMPLATES[n].truth  # noqa: E731
        self.assertEqual(T("dx_sc_seat_aisle")({"vacant": ["1A", "3C"]}, {}), "3C")
        with self.assertRaises(ValueError):
            T("dx_sc_seat_aisle")({"vacant": ["1B", "3C"]}, {})
        sh = {"a": "x", "b": "y"}
        self.assertTrue(T("dx_sc_gantt_overlap")({"bars": {"x": [1, 3], "y": [3, 5]}}, sh))
        self.assertFalse(T("dx_sc_gantt_overlap")({"bars": {"x": [4, 5], "y": [1, 3]}}, sh))
        item = {"item": {"地区": "北", "種別": "点検"}}
        self.assertTrue(T("dx_sc_filter_match")({"cond": {"地区": "すべて", "種別": "点検"}}, item))
        self.assertFalse(T("dx_sc_filter_match")({"cond": {"地区": "南", "種別": "点検"}}, item))
        pg = {"nums": [10, 12, 14, 16, 18, 20], "per": 2, "target": 14}
        self.assertEqual([T("dx_ac_page_jump")({"page": p}, pg) for p in (0, 1, 2)], ["next", "here", "prev"])
        self.assertTrue(T("dx_ac_size_budget")({"used": 80}, {"add": 20, "limit": 100}))
        self.assertFalse(T("dx_ac_size_budget")({"used": 81}, {"add": 20, "limit": 100}))
        self.assertEqual([T("dx_ac_recovery_path")({"toast": a, "bin": b}, {}) for a, b in ((True, 0), (False, 2), (False, 0))],
                         ["undo", "bin", "ask"])
        self.assertEqual([T("dx_ac_quantity_steps")({"n": n}, {"goal": 5}) for n in (3, 4, 5, 6)], ["plus2", "plus1", "go", "minus1"])
        mv = T("dx_st_move_direction")
        self.assertEqual([mv({"p1": p}, {"p0": [3, 3]}) for p in ([3, 2], [3, 4], [2, 3], [4, 3])], ["up", "down", "left", "right"])
        self.assertEqual(T("dx_st_rank_up")({"after": list("acb")}, {"before": list("abc")}), "c")
        self.assertEqual(T("dx_st_elapsed")({"t1": 605}, {"t0": 590}), "15")

    def test_families_are_distinct_and_enough_for_selection(self):
        """image / operation の dev が 25 族以上になり、しきい値を変えずに選抜まで進む。"""
        doms = ["screen", "state_change", "action", "safety"]
        self.assertEqual((ic.DEFAULTS["min_dev_families"], ic.DEFAULTS["min_gain_families"], ic.DEFAULTS["family_alpha"],
                          ic.DEFAULTS["min_gain_templates"], ic.DEFAULTS["min_acc_gain"]), (20, 5, 0.05, 2, 0.02))
        with tempfile.TemporaryDirectory() as td:
            ds = os.path.join(td, "ds")
            by, _man = build(ds, doms, 1, dev_pairs=3)
            rep, errors = dv.distinct(by)
            self.assertEqual((errors, rep["templates"], rep["distinct_rules"]), ([], 34, 34))
            fam = dv.families(by)
            for ex, added in (("image", 17), ("operation", 17)):
                self.assertGreaterEqual(fam[ex]["families"], 25)
                self.assertEqual(fam[ex]["added_families"], added)
            for ex in ("image", "operation"):
                self._round(ds, ex)

    def _round(self, ds, expert):
        h = tic.TestFullRound("test_full_round_writes_candidate")
        h.setUp()
        try:
            h.ds = ds
            c = h.make(expert=expert)
            try:
                _res, _train, dev = h.to_train(c)
                extra = {r["id"] for r in dev if dv.is_extra(r)}
                # dev 専用の行は、学習へ書き出すファイルに 1 行も出ない（外すための一覧 holdout にだけ出る）
                plan = os.path.join(c._round_dir(1), "plan")
                for n in ("text_train.jsonl", "screens_train.jsonl"):
                    rows = core.read_jsonl(os.path.join(plan, "export", n))
                    self.assertFalse([r for r in rows if r["id"] in extra or dv.is_extra(r)])
                held = {r["id"] for n in ("holdout_text.jsonl", "holdout_screens.jsonl")
                        for r in core.read_jsonl(os.path.join(plan, "holdout", n))}
                self.assertLessEqual(extra, held)
                bp, cp = h.pred(dev, tic.first()), h.pred(dev, tic.gold(0.85), h.adapter_dir(c))
                ev = c.evaluate(cp, base_pred=bp)
                self.assertEqual((ev["verdict"], ev["status"]), ("candidate", "simulated_candidate"), ev["failed"] + ev["hold"])
                # 族が足りても、改善した族が少なければ今までどおり保留
                few = sorted(i for i in extra if i.endswith("-00000-0"))[:3]
                base = {r["id"]: r["id"] not in few for r in dev}
                e, hold = ic.family_evidence(dev, base, {r["id"]: True for r in dev}, dict(ic.DEFAULTS))
                self.assertEqual(e["net"], 3)
                self.assertTrue(hold)
                self.assertFalse([x for x in hold if "min_dev_families" in x])
            finally:
                c.close()
        finally:
            h.tearDown()
            shutil.rmtree(h.tmp, ignore_errors=True)



class JapaneseDevelopmentOnly(unittest.TestCase):
    def test_v3_extends_dev_only(self):
        domains = ["ja_business", "deadline"]
        core.load_templates(domains)
        def plan(version):
            return core.plan_pairs(domains, {}, 1, 1, dev_only_pairs=3, dev_set=version)
        old, new = plan("v2"), plan("v3")
        for split in ("train", "eval"):
            self.assertEqual(old[split], new[split])
        added = new["dev"].keys() - old["dev"].keys()
        self.assertGreaterEqual(len(added), 30)
        self.assertTrue(all(core.TEMPLATES[n].dev_only for n in added))
        with tempfile.TemporaryDirectory() as td:
            by, _, _ = core.build_dataset(os.path.join(td, "ds"), new, 20261218)
            self.assertGreaterEqual(dv.families(by)["ja"]["added_families"], 30)


if __name__ == "__main__":
    unittest.main()
