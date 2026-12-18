"""screens-v3 の生成の回帰テスト（オフライン。モデルの重みは読まない）。macOS 同梱のヒラギノが要る（無ければ飛ばす）。

- eval は train / dev の組数に左右されない（PR #5: train 420→300 で eval 180 枚中 166 枚が変わった）
- タイトルバーだけ違う同じ画面が分割をまたがない（PR #5: 39 枚が越境）
- ペアの両側は背景（タイトルバー・大きさ）と設問が同じで、正解が違う
- 出力先: 中身のあるフォルダには書かない、--replace は古いものを退避、失敗しても何も残さない

    .venv-h2o/bin/python -m unittest tests/test_make_screen_pairs.py
"""
import importlib.util
import json
import os
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

# Pillow が無い環境（PyTorch 用の .venv など）では、このファイルのテストを全部飛ばす（import で落とさない）
HAVE_PIL = importlib.util.find_spec("PIL") is not None
if HAVE_PIL:
    from PIL import Image  # noqa: E402

    from scripts import make_screen_pairs as screens  # noqa: E402

    HAVE_FONTS = all(os.path.exists(os.path.join(screens.FONT_DIR, f))
                     for f in screens.FONTS_TRAIN + screens.FONTS_HELDOUT)
else:
    Image = screens = None
    HAVE_FONTS = False


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


@unittest.skipUnless(HAVE_PIL and HAVE_FONTS, "Pillow かヒラギノが無い")
class TestScreensV3(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, name, train, dev=6, ev=13, **kw):
        out = os.path.join(self.d, name)
        by, _moved = screens.build_screens(out, train, ev, 7, dev_pairs=dev, **kw)
        return out, by

    def test_eval_and_dev_fixed_when_train_changes(self):
        a, by_a = self.build("a", 20)
        b, by_b = self.build("b", 9)
        for split in ("eval", "dev"):
            ra, rb = by_a[split], by_b[split]
            self.assertEqual(len(ra), len(rb))
            for x, y in zip(ra, rb):
                self.assertEqual({k: v for k, v in x.items() if k != "images"}, {k: v for k, v in y.items() if k != "images"})
                with open(os.path.join(a, split, os.path.basename(x["images"][0])), "rb") as fa, \
                        open(os.path.join(b, split, os.path.basename(y["images"][0])), "rb") as fb:
                    self.assertEqual(fa.read(), fb.read())
        # 同じ引数なら train も同じ
        c, by_c = self.build("c", 20)
        self.assertEqual([r["content_keys"] for r in by_a["train"]], [r["content_keys"] for r in by_c["train"]])

    def test_no_family_or_body_crosses_splits(self):
        out, by = self.build("x", 30)
        self.assertEqual(screens.family_overlaps(by), [])
        # 行に残した鍵に頼らず、PNG からタイトルバーより下の画素を読み直して確かめる
        owner = {}
        for split, rows in by.items():
            for r in rows:
                im = Image.open(os.path.join(out, split, os.path.basename(r["images"][0]))).convert("RGB")
                bar = max(28, int(44 * im.width / 960))
                k = screens.body_key(im, bar)
                self.assertIn(k, r["content_keys"])
                self.assertEqual(owner.setdefault(k, split), split)
        self.assertFalse(any(r["heldout_template"] for s in ("train", "dev") for r in by[s]))
        self.assertTrue(any(r["heldout_template"] for r in by["eval"]))
        self.assertTrue(any(r["font"] != "train_fonts" for r in by["eval"]))
        self.assertTrue(all(r["font"] == "train_fonts" for s in ("train", "dev") for r in by[s]))
        man = json.load(open(os.path.join(out, "manifest.json"), encoding="utf-8"))
        self.assertEqual(man["rows"], {k: len(v) for k, v in by.items()})

    def test_title_bar_only_difference_is_blocked(self):
        """同じ乱数で同じ画面を、タイトルバーの文字だけ変えて作らせても、族が重なるので作り直される。"""
        stage = os.path.join(self.d, "stage")
        first, fams = screens.make("dev", 8, 99, stage)
        used = {k for r in first for k in r["content_keys"]}
        orig_init = screens.Canvas.__init__

        def renamed(self_, rng, fonts):
            orig_init(self_, rng, fonts)
            self_.title_name = "まったく別のアプリ名"

        with patch.object(screens.Canvas, "__init__", renamed):
            # 縛りなし: 同じ seed なら本文は同じ（タイトルバーだけ違う）→ 本文の鍵が一致することを確かめる
            same, _ = screens.make("dev", 8, 99, os.path.join(self.d, "same"))
            for x, y in zip(first, same):
                self.assertEqual(x["content_keys"], y["content_keys"])
                self.assertEqual(x["family_keys"], y["family_keys"])
            second, _ = screens.make("train", 8, 99, os.path.join(self.d, "s2"), used=set(used), blocked=set(fams))
        self.assertFalse({k for r in second for k in r["family_keys"]} & fams)
        self.assertFalse({k for r in second for k in r["content_keys"]} & used)
        self.assertEqual(screens.family_overlaps({"dev": first, "train": second}), [])
        self.assertTrue(screens.family_overlaps({"dev": first, "train": same}))

    def test_digits_only_difference_is_same_family(self):
        self.assertEqual(screens.family_key("t", ["合計 12,400円"]), screens.family_key("t", ["合計 98,700円"]))
        self.assertNotEqual(screens.family_key("t", ["合計 12,400円"]), screens.family_key("t", ["小計 12,400円"]))

    def test_pairs_share_background_and_differ_in_answer(self):
        _out, by = self.build("p", 22)
        for rows in by.values():
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertEqual(a["pair_id"], b["pair_id"])
                self.assertEqual((a["state"], a["q"], a["layout"]), (b["state"], b["q"], b["layout"]))
                self.assertNotEqual(a["gold"], b["gold"])
        for name in screens.TEMPLATES:
            c0, c1 = (x[0] for x in screens.render_pair(name, 5, screens.FONTS_TRAIN,
                                                        screens.TEMPLATES[name][1](random.Random(1))
                                                        if screens.TEMPLATES[name][1] else None, "train"))
            box = (0, 0, c0.w, c0.bar_h)
            self.assertEqual(c0.img.crop(box).tobytes(), c1.img.crop(box).tobytes(), name)
            self.assertNotEqual(screens.pixel_key(c0.img), screens.pixel_key(c1.img), name)

    def test_variety(self):
        _out, by = self.build("v", 60)
        rows = by["train"]
        self.assertGreater(len({tuple(r["layout"]["size"]) for r in rows}), 10)
        self.assertGreaterEqual(len({r["layout"]["theme"] for r in rows}), 3)
        self.assertEqual(len({r["family"] for r in rows[::2]}), len(rows) // 2)  # 組ごとに別の族
        tags = {t for r in by["eval"] for t in r["eval_tags"]}
        self.assertTrue({"small_text", "digits", "position_swap"} <= tags)

    def test_refuses_nonempty_out_and_replace_keeps_old(self):
        out = os.path.join(self.d, "o")
        os.makedirs(os.path.join(out, "train"))
        stale = os.path.join(out, "train", "train-00400-old-0.png")
        open(stale, "wb").write(b"old")
        with self.assertRaises(FileExistsError):
            screens.build_screens(out, 2, 2, 1, dev_pairs=1)
        self.assertTrue(os.path.exists(stale))
        _by, moved = screens.build_screens(out, 2, 2, 1, dev_pairs=1, replace=True)
        self.assertTrue(os.path.exists(os.path.join(moved, "train", "train-00400-old-0.png")))
        self.assertEqual(sorted(os.listdir(os.path.join(out, "train"))),
                         sorted(f"train-0000{i}-{n}-{v}.png" for i, n in enumerate(["save_result", "send_enabled"])
                                for v in (0, 1)))
        self.assertEqual(sorted(p for p in os.listdir(self.d) if "staging" in p), [])

    def test_empty_out_dir_is_ok(self):
        out = os.path.join(self.d, "e")
        os.makedirs(out)
        screens.build_screens(out, 1, 1, 1, dev_pairs=1)
        self.assertTrue(os.path.exists(os.path.join(out, "manifest.json")))

    def test_failure_leaves_nothing(self):
        out = os.path.join(self.d, "f")
        with patch.object(screens, "family_overlaps", return_value=[{"key": "x"}]):
            with self.assertRaises(RuntimeError):
                screens.build_screens(out, 2, 2, 1, dev_pairs=1)
        self.assertFalse(os.path.exists(out))
        self.assertEqual([p for p in os.listdir(self.d) if "staging" in p], [])


@unittest.skipUnless(HAVE_PIL, "Pillow が無い")
class TestKeys(unittest.TestCase):
    def test_size_in_hash_even_when_pixel_bytes_match(self):
        wide, tall = Image.new("RGB", (2, 1)), Image.new("RGB", (1, 2))
        self.assertEqual(wide.tobytes(), tall.tobytes())
        self.assertNotEqual(screens.pixel_key(wide), screens.pixel_key(tall))

    def test_body_key_ignores_title_bar(self):
        a = Image.new("RGB", (40, 30), (200, 200, 200))
        b = a.copy()
        b.paste((0, 0, 0), (0, 0, 40, 5))
        self.assertEqual(screens.body_key(a, 5), screens.body_key(b, 5))
        b.putpixel((10, 20), (1, 2, 3))
        self.assertNotEqual(screens.body_key(a, 5), screens.body_key(b, 5))


if __name__ == "__main__":
    unittest.main()
