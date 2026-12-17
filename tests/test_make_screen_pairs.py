"""Offline image generator tests. Requires Pillow, not macOS fonts or model weights."""
import io
import json
import os
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from scripts import make_screen_pairs as screens


class TestScreenPairs(unittest.TestCase):
    @contextmanager
    def capture_output(self):
        images = {}
        manifests = {}
        default_font = ImageFont.load_default()

        def save(image, path, **_kwargs):
            images[path] = image.copy()

        @contextmanager
        def open_manifest(path, *_args, **_kwargs):
            contents = io.StringIO()
            try:
                yield contents
                manifests[path] = [json.loads(row) for row in contents.getvalue().splitlines()]
            finally:
                contents.close()

        with (
            patch.object(screens.os, "makedirs"),
            patch.object(screens.Image.Image, "save", save),
            patch.object(screens, "open", open_manifest, create=True),
            patch.object(screens.ImageFont, "truetype", return_value=default_font),
        ):
            yield images, manifests

    def test_pairs_share_background_and_no_images_cross_splits(self):
        with self.capture_output() as (images, manifests):
            seen = set()
            tr = screens.make("train", 21, 20261217, "screen-test", seen=seen)
            ev = screens.make("eval", 18, 20261218, "screen-test", seen=seen)
            self.assertEqual(len(seen), len(tr) + len(ev))
            self.assertEqual(tr, manifests["screen-test/train.jsonl"])
            self.assertEqual(ev, manifests["screen-test/eval.jsonl"])
            self.assertFalse(any(r["heldout_template"] for r in tr))
            self.assertTrue(any(r["heldout_template"] for r in ev))
            self.assertTrue(any(r["font"] != "train_fonts" for r in ev))
            for rows in (tr, ev):
                for a, b in zip(rows[::2], rows[1::2]):
                    self.assertEqual(a["pair_id"], b["pair_id"])
                    self.assertEqual(a["state"], b["state"])
                    self.assertEqual(a["q"], b["q"])
                    self.assertNotEqual(a["gold"], b["gold"])
                    pa, pb = (os.path.basename(r["images"][0]) for r in (a, b))
                    im_a = images[f"screen-test/{a['split']}/{pa}"]
                    im_b = images[f"screen-test/{b['split']}/{pb}"]
                    self.assertEqual(im_a.size, im_b.size)
                    # The title bar is background; pixel equality verifies theme, app, font and placement.
                    box = (0, 0, im_a.width, int(44 * im_a.width / 960))
                    self.assertEqual(im_a.crop(box).tobytes(), im_b.crop(box).tobytes())
                    self.assertNotEqual(screens.pixel_key(im_a), screens.pixel_key(im_b))
            expected = {p: screens.pixel_key(im) for p, im in images.items()}
            images.clear()
            self.assertEqual(tr, screens.make("train", 21, 20261217, "screen-test"))
            self.assertEqual(
                {p: screens.pixel_key(im) for p, im in images.items()},
                {p: k for p, k in expected.items() if p.startswith("screen-test/train/")},
            )

    def test_size_in_hash_even_when_pixel_bytes_match(self):
        wide, tall = Image.new("RGB", (2, 1)), Image.new("RGB", (1, 2))
        self.assertEqual(wide.tobytes(), tall.tobytes())
        self.assertNotEqual(screens.pixel_key(wide), screens.pixel_key(tall))

    def test_retry_regenerates_both_halves(self):
        class TinyCanvas:
            def __init__(self, _rng, _fonts):
                self.img = Image.new("RGB", (3, 3))
                self.app = "test"

        scripted_draws = []
        backgrounds = iter([0, 0, 10, 20])

        def change_box(canvas, v, shade):
            scripted_draws.append((shade, v))
            # One variant collides only on the second attempt; it must be rerendered too.
            value = 2 if (v == 1 and shade == 10) else shade + v + 1
            ImageDraw.Draw(canvas.img).point((1, 1), fill=(value, 0, 0))
            return {"type": "noul"}, [1 - v, v]

        template = {"fake": (change_box, lambda _rng: next(backgrounds))}
        with (
            patch.object(screens, "Canvas", TinyCanvas),
            patch.object(screens, "TEMPLATES", template),
            self.capture_output() as (images, manifests),
        ):
            seen = set()
            screens.make("train", 1, 17, "screen-test", seen=seen)
            screens.make("eval", 1, 18, "screen-test", seen=seen)
            self.assertEqual(scripted_draws, [(x, y) for x in (0, 0, 10, 20) for y in (0, 1)])
            self.assertEqual(len(seen), 4)
            self.assertEqual(len(images), 4)
            self.assertEqual(len(manifests["screen-test/eval.jsonl"]), 2)
            self.assertEqual(images["screen-test/eval/eval-00000-fake-0.png"].getpixel((1, 1)), (21, 0, 0))

    def test_stage_failure_does_not_publish(self):
        @contextmanager
        def fake_stage(*_args, **_kwargs):
            yield "/test/.screens-stage"

        with (
            patch.object(screens.os, "makedirs"),
            patch.object(screens.os, "replace") as publish,
            patch.object(screens.tempfile, "TemporaryDirectory", fake_stage),
            patch.object(screens, "make", side_effect=[[], RuntimeError("展開できない")]),
        ):
            with self.assertRaisesRegex(RuntimeError, "展開できない"):
                screens.build_screens("/test/screens", 1, 1, 1)
            publish.assert_not_called()


if __name__ == "__main__":
    unittest.main()
