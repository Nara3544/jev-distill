"""synth_score.make_remedial の choice の正解位置のテスト。オフライン・CPU だけ。一時フォルダにだけ書く。

    .venv-h2o/bin/python -m unittest tests/test_remedial_positions.py

以前は元の行ごとに PairBuilder を作り直していたので、類題の 1 問目（id の末尾 -0）の正解がいつも先頭だった
（4 択 50 行のうち 25 行）。ペア内の行ごとに均等で、順番から当てられず、seed で再現することを確かめる。
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import synth_core as core  # noqa: E402
from jevdistill import synth_score as sc  # noqa: E402

HAVE_IMAGE = importlib.util.find_spec("PIL") is not None and all(
    os.path.exists(os.path.join("/System/Library/Fonts", f)) for f in core.FONTS_TRAIN + core.FONTS_HELDOUT)


def build(tmp, name, rows, templates, seed=5):
    domains = sorted(rows)
    core.load_templates(domains)
    out = os.path.join(tmp, name)
    by, _man, _ = core.build_dataset(out, core.plan_pairs(domains, rows, 2, 1, templates), seed)
    return out, by


def mistakes(by, limit=None):
    return [{"id": r["id"], "reason": "wrong"} for r in by["train"] if r["id"].endswith("-0")][:limit]


def positions(rows, v):
    return [r["gold"].index(1.0) for r in rows if r["id"].endswith(f"-{v}")]


def spread(xs, n):
    c = Counter(xs)
    return max(c[k] for k in range(n)) - min(c[k] for k in range(n))


class TestAssign(unittest.TestCase):
    def test_balanced_in_every_scope(self):
        items = [(4, t, j) for t in "abc" for _ in range(13) for j in (0, 1)] + [(3, "d", j) for _ in range(7) for j in (0, 1)]
        for seed in range(40):
            pos = sc._assign_positions(items, core.rng_for(seed, "t"))
            self.assertTrue(all(a != b for a, b in pos))
            for depth in (1, 2, 3):
                groups = {}
                for it, p in zip(items, pos):
                    groups.setdefault(it[:depth], []).append(p)
                for key, ps in groups.items():
                    self.assertLessEqual(spread([p[0] for p in ps], key[0]), 1, (seed, key))
                    self.assertLessEqual(spread([p[1] for p in ps], key[0]), 2, (seed, key))

    def test_no_order_cue(self):
        """k 組前と同じ位置になる率も、4 組ごとの区切りに全部の位置がそろう率も、偶然に近い。"""
        for v in (0, 1):
            same, total, perm, blocks = Counter(), Counter(), 0, 0
            for seed in range(80):
                xs = [p[v] for p in sc._assign_positions([(4, "t", 0)] * 200, core.rng_for(seed, "t"))]
                for lag in range(1, 13):
                    same[lag] += sum(a == b for a, b in zip(xs, xs[lag:]))
                    total[lag] += len(xs) - lag
                perm += sum(len(set(xs[i:i + 4])) == 4 for i in range(0, 200, 4))
                blocks += 50
            for lag in same:
                self.assertAlmostEqual(same[lag] / total[lag], 0.25, delta=0.02, msg=f"row -{v} lag {lag}")
            self.assertAlmostEqual(perm / blocks, 24 / 256, delta=0.03)

    def test_remainder_is_not_always_first(self):
        first = Counter(sc._assign_positions([(4, "t", 0)], core.rng_for(s, "t"))[0][0] for s in range(200))
        self.assertEqual(set(first), {0, 1, 2, 3})
        self.assertLess(max(first.values()), 80)

    def test_edge_sizes(self):
        self.assertEqual(sc._assign_positions([], core.rng_for(1, "t")), [])
        two = sc._assign_positions([(2, "t", 0)] * 4, core.rng_for(1, "t"))
        self.assertEqual(sorted(two), [(0, 1), (0, 1), (1, 0), (1, 0)])


class TestRemedialPositions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ds, cls.by = build(cls.tmp.name, "ds", {"ja_business": 120}, {"jb_route_choice"})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def make(self, name, seed=5, mist=None, **kw):
        return sc.make_remedial(self.ds, mist or mistakes(self.by, 25), os.path.join(self.tmp.name, name), seed, **kw)

    def test_fifty_rows_are_balanced(self):
        """見つかったときと同じ大きさ（4 択 25 組 50 行）。"""
        for seed in range(8):
            rows, man = self.make(f"bal{seed}", seed, per_item=1)
            self.assertEqual(len(rows), 50)
            self.assertLessEqual(spread(positions(rows, 0), 4), 1)
            self.assertLessEqual(spread(positions(rows, 1), 4), 2)
            self.assertEqual(core.check_rows({"train": rows, "dev": self.by["dev"], "eval": self.by["eval"]})["errors"], [])
            rep = man["answer_position"]["by_row_in_pair"]
            for v in (0, 1):
                c = Counter(positions(rows, v))
                self.assertEqual(rep[f"4/row-{v}"]["counts"], [c[k] for k in range(4)])
        self.assertEqual(man["position_rule"], sc.POSITION_RULE)

    def test_each_item_number_is_balanced(self):
        rows, _ = self.make("items", per_item=2)
        for j in (0, 1):
            self.assertLessEqual(spread(positions([r for r in rows if r["pair_id"].endswith(f"-{j}")], 0), 4), 1)

    def test_seed_reproduces_and_changes(self):
        a, b, c = (self.make(n, s, per_item=1)[0] for n, s in (("a", 5), ("b", 5), ("c", 6)))
        self.assertEqual(a, b)
        self.assertNotEqual(positions(a, 0), positions(c, 0))

    def test_max_new(self):
        rows, man = self.make("max", per_item=2, max_new=7)
        self.assertEqual((len(rows), man["pairs"]), (14, 7))
        self.assertLessEqual(spread(positions(rows, 0), 4), 1)

    def test_only_option_order_depends_on_position(self):
        """位置の決め方を変えても、文章・ルール・選択肢の中身・正解の選択肢は同じ。"""
        orig = sc._assign_positions
        a, _ = self.make("pa", per_item=1)
        sc._assign_positions = lambda items, rng: [(0, 1)] * len(items)
        try:
            b, _ = self.make("pb", per_item=1)
        finally:
            sc._assign_positions = orig
        self.assertEqual(set(positions(b, 0)), {0})
        for x, y in zip(a, b):
            self.assertEqual((x["id"], x["state"], x["question"], x["rule"]), (y["id"], y["state"], y["question"], y["rule"]))
            self.assertEqual(dict(zip(x["option_keys"], x["options"])), dict(zip(y["option_keys"], y["options"])))
            self.assertEqual(x["option_keys"][x["gold"].index(1.0)], y["option_keys"][y["gold"].index(1.0)])

    @unittest.skipUnless(HAVE_IMAGE, "Pillow かヒラギノが無い")
    def test_image_choice(self):
        ds, by = build(self.tmp.name, "img", {"screen": 24}, {"sc_small_status"})
        out = os.path.join(self.tmp.name, "img-rem")
        rows, _ = sc.make_remedial(ds, mistakes(by), out, 5, per_item=1)
        self.assertTrue(rows)
        n = len(rows[0]["gold"])
        self.assertLessEqual(spread(positions(rows, 0), n), 1)
        for r in rows:
            t = core.TEMPLATES[r["template"]]
            self.assertEqual(r["gold"], core.gold_vector(t, r))
            self.assertEqual(r["gold"].index(1.0), r["cues"]["gold_pos"])
            self.assertEqual(r["rule_soft"], core.soft_from_gold(r["gold"], t.eps))
            for p, sha in zip(r["images"], r["image_sha256"]):
                self.assertEqual(core.file_sha256(core.resolve(p)), sha)


if __name__ == "__main__":
    unittest.main()
