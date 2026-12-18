"""評価ゲート（jevdistill/comparison.py）と画像特徴キャッシュの単体テスト。モデルも mlx も要らない。

基準・候補の結果は、本物の h2o_eval.summarize / summarize_images と comparison.records で作る
（手で集計値を書くと、行と集計の食い違いを検出する検査が働かないため）。
"""
import copy
import importlib.util
import json
import unittest
from types import SimpleNamespace

from jevdistill import h2o_eval
from jevdistill.comparison import GROUPS, MIN_ROWS, SETS, VERSIONED, digest, gate, records
from jevdistill.feature_cache import FeatureCache, image_key, processor_fingerprint, source_key
from jevdistill.h2o_eval import _metrics, correct

N = 20  # 各セットの行数（MIN_ROWS 以上、画像は 10 組）
SETTINGS = dict(max_tokens=1024, blind=True, limit=300, sample_seed=0, sets=list(SETS), pixels=[65536, 1638400],
                prompt="cfg-digest", labels={"A": 330, "B": 425}, system="mac", machine="abc", python="3.12",
                versions={k: "1" for k in VERSIONED})


def make_recs(name, change=None):
    """1つの評価セットの行。change(i, rec) で候補の予測だけを変える。"""
    recs = []
    for i in range(N):
        side = i % 2
        gold = [1.0, 0.0] if side == 0 else [0.0, 1.0]
        p = [.9, .1] if side == 0 else [.2, .8]
        row = {"id": f"{name}-{i}", "state": "s", "gold": gold}
        bucket = "ja"
        if name == "screens":
            row.update(pair_id=f"pair-{i // 2}", images=[f"screens/{i}.png"], heldout_template=True,
                       font="maru", eval_tags=[t for t in GROUPS if t not in ("heldout_template", "heldout_font")])
            bucket = "image"
        if name == "val_kl":
            row["gold"] = None
            row["target"] = [.7, .3] if side == 0 else [.3, .7]
        rec = {"row": row, "p": p, "ms": 100.0 + i, "n_tokens": 10 + i, "bucket": bucket}
        if name == "screens":
            rec["p_blind"] = [.5 + .01 * side, .5 - .01 * side]
        if change:
            change(i, rec)
        recs.append(rec)
    return recs


def result(model="m8", adapter=None, change=None, sets=SETS):
    res = {"repeat_cache_mib": 0,
           "manifest": dict(model=model, adapter=adapter, settings=copy.deepcopy(SETTINGS), sets={})}
    everything = []
    for name in sets:
        recs = make_recs(name, (lambda i, rec, name=name: change(name, i, rec)) if change else None)
        res[name] = h2o_eval.summarize_images(recs) if name == "screens" else h2o_eval.summarize(recs)
        res["manifest"]["sets"][name] = records(recs, image_digest=lambda path: "sha:" + path)
        everything += recs
    res["latency_all"] = h2o_eval.summarize(everything)["latency_ms"]
    res["memory"] = dict(phys_footprint_peak_gb=5.0, phys_footprint_peak_scope="eval_interval")
    return json.loads(json.dumps(res))  # 実際の結果ファイルと同じく JSON を通す


def rows(res, name="screens"):
    return res["manifest"]["sets"][name]["rows"]


class Comparison(unittest.TestCase):
    def assertStatus(self, cand, status, base=None, contains=None):
        r = gate(base or result(), cand)
        self.assertEqual(r["status"], status, r)
        self.assertEqual(r["adopt"], status == "pass")
        if contains:
            self.assertTrue(any(contains in m for m in r["missing"] + r["worse"]), r)
        return r

    def test_same_inputs_pass(self):
        r = self.assertStatus(result(), "pass")
        self.assertEqual(r["max_diff"], 0)
        self.assertEqual(r["groups"]["digits"], dict(n=N, base=N, candidate=N))

    def test_adapter_with_identical_outputs_passes(self):
        self.assertStatus(result(adapter="lora"), "pass")

    def test_limit_zero_is_a_setting_not_missing(self):
        base, cand = result(), result()
        for obj in (base, cand):
            obj["manifest"]["settings"]["limit"] = 0
        self.assertStatus(cand, "pass", base=base)

    def test_non_finite_anywhere(self):
        for where in ("row", "summary", "latency", "memory", "by_source"):
            c = result()
            if where == "row":
                rows(c)[0]["p"] = [float("nan"), 1.0]
            elif where == "summary":
                c["screens"]["acc"] = float("inf")
            elif where == "latency":
                c["latency_all"]["image"]["p95"] = float("nan")
            elif where == "memory":
                c["memory"]["phys_footprint_peak_gb"] = float("inf")
            else:
                c["ja"]["by_source"]["?"]["nll"] = float("nan")
            with self.subTest(where=where):
                self.assertStatus(c, "incomplete", contains="non-finite")

    def test_probability_must_be_numeric_distribution(self):
        for bad in (["0.9", "0.1"], [True, False], [.9, .2], [1.2, -.2], [1.0], None):
            c = result()
            rows(c)[0]["p"] = bad
            with self.subTest(bad=bad):
                self.assertStatus(c, "incomplete")

    def test_summary_must_match_rows(self):
        for path in (("screens", "acc"), ("ja", "nll"), ("val", "brier"), ("jeval", "ece"),
                     ("val_kl", "teacher_kl"), ("screens", "image_heldout_font", "pair_acc"),
                     ("screens", "image", "blind_acc"), ("screens", "image_heldout_templates", "n")):
            c = result()
            obj = c
            for k in path[:-1]:
                obj = obj[k]
            obj[path[-1]] += 0.01
            with self.subTest(path=path):
                self.assertStatus(c, "incomplete", contains="summary mismatch")
        c = result()
        del c["ja"]["nll"]
        self.assertStatus(c, "incomplete", contains="summary mismatch")

    def test_summary_mismatch_in_baseline_is_caught_too(self):
        base = result()
        base["screens"]["image"]["pair_acc"] = 0.5
        self.assertStatus(result(), "incomplete", base=base, contains="base screens image")

    def test_row_identity_order_and_duplicates(self):
        def swap(res):
            data = res["manifest"]["sets"]["ja"]
            data["rows"][0], data["rows"][1] = data["rows"][1], data["rows"][0]
            data["hash"] = digest([r["key"] for r in data["rows"]])

        c = result()
        swap(c)
        self.assertStatus(c, "incomplete")
        for field, value in (("id", "other"), ("pair", "other"), ("skipped", "too_long"), ("key", "x"),
                             ("gold", [0.0, 1.0]), ("tokens", 999), ("tags", ["digits"])):
            c = result()
            rows(c)[0][field] = value
            with self.subTest(field=field):
                self.assertStatus(c, "incomplete")
        base, cand = result(), result()
        for obj in (base, cand):
            data = obj["manifest"]["sets"]["val"]
            data["rows"][1]["key"] = data["rows"][0]["key"]
            data["hash"] = digest([r["key"] for r in data["rows"]])
        self.assertStatus(cand, "incomplete", base=base, contains="duplicate")
        c = result()
        rows(c).pop()
        self.assertStatus(c, "incomplete")

    def test_settings_must_match_and_be_complete(self):
        for key, value in (("prompt", "other"), ("labels", {"A": 1, "B": 2}), ("pixels", [65536, 131072]),
                           ("sample_seed", 1), ("max_tokens", 4096), ("sets", ["ja"])):
            c = result()
            c["manifest"]["settings"][key] = value
            with self.subTest(key=key):
                self.assertStatus(c, "incomplete", contains="settings differ")
        base, cand = result(), result()
        for obj in (base, cand):
            obj["manifest"]["settings"]["versions"]["mlx-vlm"] = None
        self.assertStatus(cand, "incomplete", base=base, contains="versions")
        base, cand = result(), result()
        for obj in (base, cand):
            del obj["manifest"]["settings"]["prompt"]
        self.assertStatus(cand, "incomplete", base=base, contains="missing setting prompt")
        base, cand = result(), result()
        for obj in (base, cand):
            obj["manifest"]["settings"]["blind"] = False
        self.assertStatus(cand, "incomplete", base=base)

    def test_one_change_at_a_time(self):
        self.assertStatus(result(model="m4", adapter="lora"), "incomplete", contains="multiple changes")
        c = result(model="m4")
        c["repeat_cache_mib"] = 64
        self.assertStatus(c, "incomplete", contains="multiple changes")
        self.assertStatus(result(), "incomplete", base=result(adapter="lora"), contains="baseline")

    def test_required_sets_and_parts(self):
        self.assertStatus(result(sets=SETS[:-1]), "incomplete")
        for field in ("ja", "memory", "latency_all", "manifest"):
            c = result()
            del c[field]
            with self.subTest(field=field):
                self.assertStatus(c, "incomplete")

    def test_tags_need_enough_rows_per_group(self):
        def drop(name, i, rec):
            if name == "screens" and i >= MIN_ROWS - 2:
                rec["row"]["eval_tags"] = [t for t in rec["row"]["eval_tags"] if t != "digits"]

        r = self.assertStatus(result(change=drop), "incomplete", base=result(change=drop),
                              contains="insufficient tagged screens: digits")
        self.assertEqual(r["groups"]["digits"]["n"], MIN_ROWS - 2)

    def test_tie_counts_as_wrong(self):
        self.assertFalse(correct([.5, .5], [1.0, 0.0]))
        self.assertTrue(correct([.6, .4], [.5, .5]))  # 正解側の同率は、そのどれかに当たれば正解
        self.assertEqual(_metrics([[.5, .5]], [[1.0, 0.0]])["acc"], 0.0)

        def tie(name, i, rec):
            if name == "screens" and i == 0:
                rec["p"] = [.5, .5]

        r = self.assertStatus(result(change=tie), "reject")
        self.assertEqual(r["regressions"], [["screens", "screens-0"]])
        self.assertEqual(r["pair_regressions"], ["pair-0"])
        self.assertIn("screens group digits", r["worse"])

    def test_regression_is_rejected(self):
        def flip(name, i, rec):
            if name == "ja" and i == 3:
                rec["p"] = [.9, .1]

        r = self.assertStatus(result(change=flip), "reject")
        self.assertEqual(r["regressions"], [["ja", "ja-3"]])
        self.assertIn("ja acc", r["worse"])

    def test_pair_must_be_a_contrast(self):
        def same_gold(name, i, rec):
            if name == "screens" and i == 1:
                rec["row"]["gold"] = [1.0, 0.0]
                rec["p"] = [.9, .1]

        self.assertStatus(result(change=same_gold), "incomplete", base=result(change=same_gold),
                          contains="contrast")

    def test_blind_control_required_for_screens(self):
        c = result()
        rows(c)[3]["blind"] = None
        self.assertStatus(c, "incomplete", contains="missing blind")

    def test_teacher_kl_worse_is_rejected(self):
        def drift(name, i, rec):
            if name == "val_kl":
                rec["p"] = [.95, .05] if i % 2 == 0 else [.05, .95]

        r = self.assertStatus(result(change=drift), "reject")
        self.assertIn("teacher KL", r["worse"])

    def test_exact_change_must_keep_outputs(self):
        def nudge(name, i, rec):
            if name == "jeval" and i == 0:
                rec["p"] = [.89, .11]

        c = result(change=nudge)
        c["repeat_cache_mib"] = 64  # 値を変えないはずの最適化
        r = self.assertStatus(c, "reject")
        self.assertIn("jeval changed output jeval-0", r["worse"])

    def test_soft_gold(self):
        self.assertGreater(_metrics([[.99, .01]], [[.6, .4]])["nll"], 1.8)

    def test_record_key_tracks_image_content(self):
        rec = make_recs("screens")[:1]
        a = records(rec, image_digest=lambda p: "v1")
        b = records(rec, image_digest=lambda p: "v2")
        self.assertNotEqual(a["rows"][0]["key"], b["rows"][0]["key"])
        self.assertEqual(a["rows"][0]["tags"], sorted(GROUPS))


class Cache(unittest.TestCase):
    def test_lru_limits(self):
        for count in (0, 1, 256):
            c = FeatureCache(count, 6)
            for k in "ab":
                c.put(k, SimpleNamespace(nbytes=3))
            self.assertEqual(len(c.entries), min(count, 2))
            c.get("a")
            c.put("c", SimpleNamespace(nbytes=3))
            self.assertIsNone(c.get("b"))
            if count == 256:
                self.assertIsNotNone(c.get("a"))
            c.put("d", SimpleNamespace(nbytes=7))
            self.assertIsNone(c.get("d"))
            self.assertLessEqual(c.peak, 6)
        c = FeatureCache(1, 0)
        c.put(1, SimpleNamespace(nbytes=1))
        self.assertIsNone(c.get(1))
        self.assertRaises(ValueError, FeatureCache, -1, 1)

    def test_disabled_or_keyless_does_not_count(self):
        c = FeatureCache(0, 0)
        self.assertFalse(c.enabled)
        self.assertIsNone(c.get("a"))
        c.put("a", SimpleNamespace(nbytes=1))
        self.assertEqual(c.stats()["misses"], 0)
        c = FeatureCache(2, 10)
        self.assertIsNone(c.get(None))
        c.put(None, SimpleNamespace(nbytes=1))
        self.assertEqual((c.stats()["misses"], c.stats()["count"]), (0, 0))

    def test_oversize_and_replacement_accounting(self):
        c = FeatureCache(4, 10)
        c.put("big", SimpleNamespace(nbytes=11))
        c.put("a", SimpleNamespace(nbytes=4))
        c.put("a", SimpleNamespace(nbytes=6))  # 同じキーの置き換えは二重に数えない
        s = c.stats()
        self.assertEqual((s["oversize"], s["bytes"], s["count"], s["evictions"]), (1, 6, 1, 0))
        c.clear()
        self.assertEqual((c.stats()["bytes"], c.stats()["count"]), (0, 0))

    def test_processor_output_key(self):
        import numpy as np
        out = dict(pixel_values=np.zeros((2, 3), dtype=np.float32), image_grid_thw=np.ones((1, 3), dtype=np.int64))
        a = image_key(out, (1, 2))
        self.assertNotEqual(a, image_key(out, (1, 3)))
        self.assertEqual(a, image_key(dict(out, pixel_values=np.asfortranarray(out["pixel_values"])), (1, 2)))
        self.assertNotEqual(a, image_key(dict(out, pixel_values=out["pixel_values"].reshape(3, 2)), (1, 2)))
        out["pixel_values"][0, 0] = 1
        self.assertNotEqual(a, image_key(out, (1, 2)))

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow が無い")
    def test_source_key(self):
        from PIL import Image

        class IP:
            def __init__(self, merge):
                self.merge_size = merge

            def to_dict(self):
                return {"merge_size": self.merge_size, "patch_size": 16}

        im = Image.new("RGB", (8, 4), (10, 20, 30))
        fp = processor_fingerprint(SimpleNamespace(image_processor=IP(2)))
        key = source_key([im], (1, 2), fp)
        self.assertEqual(key, source_key([im.copy()], (1, 2), fp))
        self.assertNotEqual(key, source_key([im], (1, 3), fp))
        self.assertNotEqual(key, source_key([im], (1, 2), processor_fingerprint(SimpleNamespace(image_processor=IP(1)))))
        self.assertNotEqual(key, source_key([im.resize((4, 8))], (1, 2), fp))
        self.assertNotEqual(key, source_key([im, im], (1, 2), fp))
        changed = im.copy()
        changed.putpixel((7, 3), (10, 20, 31))
        self.assertNotEqual(key, source_key([changed], (1, 2), fp))
        other = Image.new("RGB", (4, 4))
        self.assertNotEqual(source_key([im, other], (1, 2), fp), source_key([other, im], (1, 2), fp))


if __name__ == "__main__":
    unittest.main()
