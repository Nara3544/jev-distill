"""ui32（Issue #11 追記の補助テスト）の設計・近道の検算・採点・比較ゲート・読み込み・生成。CPU だけ、モデルは読まない。

    python -m unittest tests.test_ui32
画像の生成のテストだけは Pillow と macOS のヒラギノが要る（無ければ飛ばす）。
"""
import copy
import hashlib
import importlib.util
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jevdistill import comparison, ui32  # noqa: E402
from jevdistill.comparison import VERSIONED, gate, gate_ui32, records  # noqa: E402

HAVE_PIL = importlib.util.find_spec("PIL") is not None


def rows():
    return ui32.make_rows(ui32.design(), lambda sc: f"data/ui32/{sc['screen']}.png")


# ---------------------------------------------------------------- 予測の作り方（物理的な側を選ぶ規則）
def by_side(rule):
    """rule(row) → 選ぶ物理的な側（None なら同率）。shim の順の確率にする。"""
    def predict(row):
        side = rule(row)
        if side is None:
            return [0.5, 0.5]
        return [0.9 if s == side else 0.1 for s in row["ui32"]["sides"]]
    return predict


PERFECT = by_side(lambda r: r["ui32"]["correct_side"])
ALWAYS_A = lambda r: [0.9, 0.1]  # noqa: E731  回答文字に偏る（物理的な側は対応で入れ替わる）
ALWAYS_RIGHT = by_side(lambda r: "right")
GREEN = by_side(lambda r: r["ui32"]["green_side"])


def items(predict, rs=None):
    rs = rows() if rs is None else rs
    return [dict(id=r["id"], gold=r["gold"], p=predict(r), ui32=r["ui32"]) for r in rs]


class Design(unittest.TestCase):
    def test_generated_rows_pass_design_checks(self):
        rs = rows()
        self.assertEqual(ui32.check_design(rs), [])
        self.assertEqual(len(rs), 32)
        self.assertEqual(len({r["images"][0] for r in rs}), 16)

    def test_declared_rule_recomputes_every_answer_from_values(self):
        for r in rows():
            self.assertEqual(ui32.declared_side(r["ui32"]), r["ui32"]["correct_side"], r["id"])

    def test_shortcuts_cannot_pass(self):
        report = ui32.shortcut_report(rows())
        self.assertEqual(report, ui32.EXPECTED_SHORTCUTS)
        self.assertEqual(report["declared_rule"], dict(correct=32, both_sides=16))
        for name in ("green_frame", "always_right", "first_option", "text_only"):
            self.assertEqual(report[name], dict(correct=16, both_sides=0), name)

    def test_tampered_designs_are_rejected(self):
        def broken(change):
            rs = copy.deepcopy(rows())
            change(rs)
            return ui32.check_design(rs)

        cases = {
            "drop": lambda rs: rs.pop(),
            "duplicate": lambda rs: rs.append(copy.deepcopy(rs[0])),
            "order_not_reversed": lambda rs: rs[1]["q"].update(criteria=dict(rs[0]["q"]["criteria"])),
            "gold_flipped": lambda rs: rs[0].update(gold=rs[0]["gold"][::-1]),
            "green_follows_answer": lambda rs: [r["ui32"].update(green_side=r["ui32"]["correct_side"]) for r in rs],
            "text_differs_in_unit": lambda rs: rs[0]["q"].update(instructions="別の問い"),
            "value_changed": lambda rs: rs[0]["ui32"]["cards"][rs[0]["ui32"]["correct_side"]].update(入金額=1),
            "same_image_in_unit": lambda rs: [r.update(images=["data/ui32/x.png"]) for r in rs],
            "two_images": lambda rs: rs[0].update(images=rs[0]["images"] * 2),
            "missing_meta": lambda rs: rs[0].pop("ui32"),
        }
        for name, change in cases.items():
            with self.subTest(name=name):
                self.assertTrue(broken(change), name)


class Scoring(unittest.TestCase):
    def test_perfect(self):
        s = ui32.summarize(items(PERFECT))
        self.assertEqual((s["correct"], s["both_sides"], s["order_flips"], s["color_flips"]), (32, 16, 0, 0))

    def test_shortcut_models(self):
        # (正解, 左右両側, 順序の反転, 色の反転)
        expect = {"always_A": (ALWAYS_A, (16, 0, 16, 0)), "always_right": (ALWAYS_RIGHT, (16, 0, 0, 0)),
                  "green": (GREEN, (16, 0, 0, 16))}
        for name, (predict, want) in expect.items():
            s = ui32.summarize(items(predict))
            with self.subTest(name=name):
                self.assertEqual((s["correct"], s["both_sides"], s["order_flips"], s["color_flips"]), want)

    def test_ties_and_unanswered_count_as_wrong_and_flip(self):
        target = rows()[0]["id"]
        s = ui32.summarize(items(lambda r: [0.5, 0.5] if r["id"] == target else PERFECT(r)))
        self.assertEqual((s["correct"], s["both_sides"], s["order_flips"], s["color_flips"]), (31, 15, 1, 1))
        s = ui32.summarize(items(lambda r: None if r["id"] == target else PERFECT(r)))
        self.assertEqual((s["answered"], s["correct"], s["acc"]), (31, 31, 31 / 32))

    def test_compare_finds_regressions_and_new_flips(self):
        found = ui32.compare(items(PERFECT), items(ALWAYS_A))
        self.assertEqual((len(found["regressions"]), len(found["unit_regressions"]),
                          len(found["new_order_flips"]), len(found["new_color_flips"])), (16, 16, 16, 0))
        found = ui32.compare(items(PERFECT), items(GREEN))
        self.assertEqual(len(found["new_color_flips"]), 16)
        # 基準で既に反転していた組は「新規」に数えない
        found = ui32.compare(items(ALWAYS_A), items(ALWAYS_A))
        self.assertEqual(found, dict(regressions=[], unit_regressions=[], new_order_flips=[], new_color_flips=[]))


# ---------------------------------------------------------------- 比較ゲート
SETTINGS = dict(max_tokens=4096, blind=True, limit=300, sample_seed=0, sets=["ui32"], pixels=[65536, 1638400],
                prompt="cfg", labels={"A": 330, "B": 425}, system="mac", machine="abc", python="3.12",
                versions={k: "1" for k in VERSIONED})


def recs_for(predict, rs=None, names=None, prompt=None, skip=()):
    out = []
    for r in rows() if rs is None else rs:
        text = json.dumps([r["state"], r["q"]], ensure_ascii=False)
        rec = {"row": r, "n_tokens": 300, "ms": 100.0, "bucket": "image",
               "names": names(r) if names else [ui32.OPTION_NAMES[s] for s in r["ui32"]["sides"]],
               "labels": [330, 425],
               "prompt": prompt(r) if prompt else hashlib.sha256(text.encode()).hexdigest()}
        if r["id"] in skip:
            rec["skipped"] = "too_long"
        else:
            rec["p"] = predict(r)
        out.append(rec)
    return out


def result(predict=PERFECT, adapter=None, sets=("ui32",), **kw):
    recs = recs_for(predict, **kw)
    res = {"repeat_cache_mib": 0,
           "manifest": dict(model="m8", adapter=adapter, settings=dict(copy.deepcopy(SETTINGS), sets=list(sets)),
                            sets={"ui32": records(recs, image_digest=lambda p: "sha:" + p)}),
           "ui32": ui32.summarize(ui32.items_from_recs(recs))}
    return json.loads(json.dumps(res))


class Gate(unittest.TestCase):
    def check(self, cand, status, base=None, contains=None, fn=gate_ui32):
        r = fn(base or result(), cand)
        self.assertEqual(r["status"], status, r)
        self.assertEqual(r["adopt"], status == "pass")
        if contains:
            self.assertTrue(any(contains in m for m in r["missing"] + r["worse"]), r)
        return r

    def test_same_passes(self):
        r = self.check(result(adapter="lora"), "pass")
        self.assertEqual(r["ui32"]["candidate"]["both_sides"], 16)

    def test_shortcut_candidates_are_rejected(self):
        r = self.check(result(ALWAYS_A, adapter="lora"), "reject", contains="ui32 new_order_flips: 16")
        self.assertEqual(len(r["ui32"]["unit_regressions"]), 16)
        self.check(result(GREEN, adapter="lora"), "reject", contains="ui32 new_color_flips: 16")
        self.check(result(ALWAYS_RIGHT, adapter="lora"), "reject", contains="ui32 unit_regressions: 16")

    def test_single_regression_is_rejected(self):
        target = rows()[5]["id"]
        cand = result(lambda r: PERFECT(r)[::-1] if r["id"] == target else PERFECT(r), adapter="lora")
        r = self.check(cand, "reject")
        self.assertEqual(r["ui32"]["regressions"], [target])
        self.assertEqual(len(r["ui32"]["unit_regressions"]), 1)

    def test_unanswered_is_not_excluded(self):
        target = rows()[0]["id"]
        # 片方だけ未回答 → 行の不一致で止まる
        self.check(result(skip={target}, adapter="lora"), "incomplete", contains="skipped")
        # 両方で未回答 → 除外せず誤答として数え、それでも合格にしない
        r = self.check(result(skip={target}, adapter="lora"), "incomplete", base=result(skip={target}),
                       contains="unanswered")
        self.assertEqual(r["ui32"]["candidate"]["correct"], 31)
        self.assertEqual(r["ui32"]["candidate"]["both_sides"], 15)

    def test_shim_names_and_prompts_must_match_design(self):
        same_names = dict(names=lambda r: ["左", "右"])
        self.check(result(**same_names), "incomplete", base=result(**same_names), contains="候補名")
        same_prompt = dict(prompt=lambda r: "p")
        self.check(result(**same_prompt), "incomplete", base=result(**same_prompt), contains="プロンプト")
        per_row = dict(prompt=lambda r: r["id"])  # unit の 2 問で文字が違う（文字だけの近道が残る）
        self.check(result(**per_row), "incomplete", base=result(**per_row), contains="unit")
        c = result()
        c["manifest"]["sets"]["ui32"]["rows"][0]["names"] = ["右", "左"]
        self.check(c, "incomplete", contains="mismatch names")

    def test_summary_must_match_rows(self):
        for key in ("both_sides", "order_flips", "color_flips", "correct"):
            c = result(adapter="lora")
            c["ui32"][key] -= 1 if key == "correct" else -1
            with self.subTest(key=key):
                self.check(c, "incomplete", contains="summary mismatch")

    def test_requested_sets_cannot_be_dropped_or_added_silently(self):
        c = result()
        del c["manifest"]["sets"]["ui32"]
        self.check(c, "incomplete", contains="requested sets missing")
        base, cand = result(), result()
        for obj in (base, cand):
            obj["manifest"]["settings"]["sets"] = []
        self.check(cand, "incomplete", base=base, contains="required sets not requested")
        base, cand = result(), result()
        for obj in (base, cand):
            obj["manifest"]["settings"]["sets"] = ["ui32", "ui33"]
        self.check(cand, "incomplete", base=base, contains="unknown sets")
        self.check(result(sets=("ui32",)), "incomplete", base=result(sets=("ui32", "ja")), contains="settings differ")

    def test_broken_groups_are_incomplete(self):
        def both(change):
            base, cand = result(), result(adapter="lora")
            for obj in (base, cand):
                data = obj["manifest"]["sets"]["ui32"]
                change(data["rows"])
                data["hash"] = comparison.digest([r["key"] for r in data["rows"]])
            return base, cand

        for name, change in {
            "row_dropped": lambda rs: rs.pop(),
            "green_moved": lambda rs: rs[0]["ui32"].update(green_side=ui32.OTHER[rs[0]["ui32"]["green_side"]]),
            "gold_flipped": lambda rs: rs[3].update(gold=rs[3]["gold"][::-1]),
            "labels_differ": lambda rs: rs[2].update(labels=[425, 330]),
        }.items():
            base, cand = both(change)
            with self.subTest(name=name):
                self.check(cand, "incomplete", base=base)

    def test_non_finite_and_bad_probabilities(self):
        for bad in ([float("nan"), 1.0], [0.6, 0.6], ["0.9", "0.1"], [1.0]):
            c = result(adapter="lora")
            c["manifest"]["sets"]["ui32"]["rows"][0]["p"] = bad
            with self.subTest(bad=bad):
                self.check(c, "incomplete")

    def test_main_gate_includes_ui32_when_requested(self):
        from tests import test_h2o_comparison as main

        def combined(predict, adapter=None):
            res = main.result(adapter=adapter)
            extra = result(predict, adapter=adapter)
            res["manifest"]["settings"]["sets"].append("ui32")
            res["manifest"]["sets"]["ui32"] = extra["manifest"]["sets"]["ui32"]
            res["ui32"] = extra["ui32"]
            return res

        self.check(combined(PERFECT, "lora"), "pass", base=combined(PERFECT), fn=gate)
        self.check(combined(ALWAYS_A, "lora"), "reject", base=combined(PERFECT), fn=gate, contains="ui32")
        c = combined(PERFECT, "lora")
        c["manifest"]["settings"]["sets"].remove("ui32")
        b = combined(PERFECT)
        b["manifest"]["settings"]["sets"].remove("ui32")
        self.check(c, "incomplete", base=b, fn=gate, contains="unrequested")


# ---------------------------------------------------------------- 読み込み（評価 CLI）
class Load(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, "ui32")
        os.makedirs(self.out)
        rel = lambda sc: os.path.relpath(os.path.join(self.out, sc["screen"] + ".png"), ROOT)  # noqa: E731
        self.rows = ui32.make_rows(ui32.design(), rel)
        images = {}
        for r in self.rows:
            path = os.path.join(ROOT, r["images"][0])
            with open(path, "wb") as f:
                f.write(r["ui32"]["screen"].encode())
            images[r["images"][0]] = ui32.sha256_file(path)
        self.path = os.path.join(self.out, "eval.jsonl")
        with open(self.path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in self.rows)
        self.man = dict(version=ui32.VERSION, rows_sha256=ui32.sha256_file(self.path), images=images)
        self.write_manifest()

    def tearDown(self):
        self.tmp.cleanup()

    def write_manifest(self):
        with open(os.path.join(self.out, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(self.man, f)

    def test_valid(self):
        self.assertEqual(len(ui32.load(self.path)), 32)

    def test_missing_or_tampered(self):
        with self.assertRaisesRegex(ValueError, "無い"):
            ui32.load(os.path.join(self.out, "nope.jsonl"))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "manifest と違う"):
            ui32.load(self.path)

    def test_image_changed(self):
        with open(os.path.join(ROOT, self.rows[0]["images"][0]), "ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "画像"):
            ui32.load(self.path)

    def test_manifest_rows_match_but_design_broken(self):
        rs = copy.deepcopy(self.rows)
        rs[0]["gold"] = rs[0]["gold"][::-1]
        with open(self.path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
        self.man["rows_sha256"] = ui32.sha256_file(self.path)
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "設計検査"):
            ui32.load(self.path)

    def test_eval_cli_stops_before_loading_model(self):
        argv = ["eval_h2o_student.py", "--name", "x", "--sets", "ui32", "--ui32", os.path.join(self.out, "nope.jsonl")]
        err = io.StringIO()
        # モデルの import まで進んだら ImportError になる（SystemExit にはならない）
        with mock.patch.object(sys, "argv", argv), mock.patch("sys.stderr", err), \
                mock.patch.dict(sys.modules, {"jevdistill.h2o_student": None}):
            with self.assertRaises(SystemExit) as cm:
                runpy.run_path(os.path.join(ROOT, "scripts", "eval_h2o_student.py"), run_name="__main__")
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("ui32 の行が無い", err.getvalue())


# ---------------------------------------------------------------- 画像の生成（Pillow とヒラギノ）
def _have_fonts():
    if not HAVE_PIL:
        return False
    mod = runpy.run_path(os.path.join(ROOT, "scripts", "make_ui32.py"), run_name="make_ui32_probe")
    return os.path.exists(mod["FONT_REGULAR"]) and os.path.exists(mod["FONT_BOLD"])


@unittest.skipUnless(_have_fonts(), "Pillow かヒラギノが無い")
class Generate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("make_ui32", os.path.join(ROOT, "scripts", "make_ui32.py"))
        cls.mk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mk)
        cls.fonts = (cls.mk.FONT_REGULAR, cls.mk.FONT_BOLD)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, "ui32")

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_and_load(self):
        self.mk.build(self.out, self.fonts, None, log=lambda *_: None)
        names = sorted(os.listdir(self.out))
        self.assertEqual(sum(n.endswith(".png") for n in names), 16)
        rs = ui32.load(os.path.join(self.out, "eval.jsonl"))
        self.assertEqual(len(rs), 32)
        with open(os.path.join(self.out, "manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
        self.assertEqual(man["shortcuts"], ui32.EXPECTED_SHORTCUTS)
        self.assertFalse(man["shim_checked"])
        # 同じ画面の 2 問は同じ画像ファイル
        by_screen = {}
        for r in rs:
            by_screen.setdefault(r["ui32"]["screen"], set()).add(r["images"][0])
        self.assertTrue(all(len(v) == 1 for v in by_screen.values()))

    def test_refuses_to_overwrite_and_replace_keeps_old(self):
        self.mk.build(self.out, self.fonts, None, log=lambda *_: None)
        with self.assertRaises(SystemExit):
            self.mk.build(self.out, self.fonts, None, log=lambda *_: None)
        _out, moved = self.mk.build(self.out, self.fonts, None, replace=True, log=lambda *_: None)
        self.assertTrue(os.path.exists(os.path.join(moved, "eval.jsonl")))
        self.assertEqual(len(ui32.load(os.path.join(self.out, "eval.jsonl"))), 32)

    def test_pixel_checks_catch_leaks(self):
        from PIL import ImageDraw

        images = {sc["screen"]: self.mk.render(sc, self.fonts) for sc in ui32.design()}
        self.assertEqual(self.mk.pixel_checks(images), [])
        leak = images[ui32.screen_id("payment", "left", "left")]
        ImageDraw.Draw(leak).point((5, 300), fill=(0, 255, 0))  # 枠の帯と値の欄の外に、緑枠側だけの違い
        problems = self.mk.pixel_checks(images)
        self.assertTrue(any("緑枠" in p for p in problems), problems)
        self.assertTrue(any("正解位置" in p for p in problems), problems)

    @unittest.skipUnless(os.path.exists(os.path.join(ROOT, "models", "h2o-lightning-4b-8bit", "h2o_lightning_shim.py")),
                         "shim が無い")
    def test_real_shim_names_are_reversed(self):
        recs = self.mk.shim_records(rows(), os.path.join(ROOT, "models", "h2o-lightning-4b-8bit"))
        self.assertEqual(ui32.check_prompts(recs), [])
        self.assertEqual({tuple(r["names"]) for r in recs}, {("左", "右"), ("右", "左")})


if __name__ == "__main__":
    unittest.main()
