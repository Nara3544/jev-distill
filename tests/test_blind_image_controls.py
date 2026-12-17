"""Matched image-versus-blind controls, no model required."""
from __future__ import annotations

import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from jevdistill import h2o_eval


def image_rec(i, is_correct, blind_correct=None):
    y = [0.0, 1.0]
    n = [1.0, 0.0]
    row = {"id": str(i), "pair_id": str(i // 2), "images": ["screenshot.png"], "gold": y,
           "heldout_template": i >= 6, "font": "held" if i % 2 else "train_fonts"}
    result = {"row": row, "p": y if is_correct else n, "bucket": "image", "ms": 1.0, "n_tokens": 30}
    if blind_correct is not None:
        result["p_blind"] = y if blind_correct else n
    return result


class TestMatchedBlindControl(unittest.TestCase):
    def test_partial_controls_never_fabricate_full_image_gain(self):
        rs = [image_rec(i, i < 7, False if i >= 8 else None) for i in range(10)]
        im = h2o_eval.summarize_images(rs)["image"]
        self.assertEqual(im["acc"], 0.7)
        self.assertEqual(im["blind_n"], 2)
        self.assertEqual(im["blind_acc"], 0.0)
        self.assertEqual(im["image_acc_on_blind_rows"], 0.0)
        self.assertEqual(im["paired_image_gain"], 0.0)
        self.assertIsNone(im["image_gain"])

    def test_full_controls_preserve_metric(self):
        rs = [image_rec(i, i < 7, i < 3) for i in range(10)]
        im = h2o_eval.summarize_images(rs)["image"]
        self.assertEqual(im["blind_n"], 10)
        self.assertAlmostEqual(im["image_gain"], 0.4)
        self.assertEqual(im["image_gain"], im["paired_image_gain"])
        self.assertEqual(im["image_acc_on_blind_rows"], im["acc"])

    def test_no_controls_are_reported_as_unspecified(self):
        im = h2o_eval.summarize_images([image_rec(0, True), image_rec(1, False)])["image"]
        self.assertEqual(im["blind_n"], 0)
        self.assertIsNone(im["image_gain"])
        self.assertNotIn("blind_acc", im)

    def test_coverage_is_reported_per_stratum(self):
        result = h2o_eval.summarize_images([image_rec(i, True, False if i >= 6 else None) for i in range(10)])
        self.assertIsNone(result["image"]["image_gain"])
        self.assertEqual(result["image_heldout_templates"]["blind_n"], 4)
        self.assertEqual(result["image_heldout_templates"]["image_gain"], 1.0)
        self.assertEqual(result["image_seen_templates"]["blind_n"], 0)
        self.assertIsNone(result["image_seen_templates"]["image_gain"])

    def test_blank_writer_creates_real_rgb_white_png_atomically(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow optional; not required by other image metrics tests")
        raw_open = Image.open
        image = Image.new("RGBA", (53, 31), (2, 40, 100, 6))
        buf = io.BytesIO()
        original_save = Image.Image.save
        original_save(image, buf, format="PNG")
        picture = buf.getvalue()
        written, replacements = {}, []
        mock_file = SimpleNamespace(name="/fake-run/random.png")
        def save(im, path, **kw):
            data = io.BytesIO()
            original_save(im, data, format="PNG")
            written[path] = data.getvalue()
        def replace(source, dest):
            written[dest] = written.pop(source)
            replacements.append((source, dest))
        import sys
        with patch.dict(sys.modules, {"jevdistill.h2o_student": SimpleNamespace(resolve=lambda p: p)}):
            with patch.object(Image, "open", side_effect=lambda name: raw_open(io.BytesIO(picture))), (
                patch.object(Image.Image, "save", new=save)
            ), patch.object(h2o_eval.os, "makedirs"), patch.object(
                h2o_eval.os.path, "exists", side_effect=lambda p: p in written
            ), patch.object(
                h2o_eval.tempfile, "NamedTemporaryFile"
            ) as fs, patch.object(h2o_eval.os, "replace", side_effect=replace):
                fs.return_value.__enter__.return_value = mock_file
                self.assertEqual(h2o_eval.blank_like("source.png", "/fake-run"), "/fake-run/blank_53x31.png")
                self.assertEqual(h2o_eval.blank_like("source.png", "/fake-run"), "/fake-run/blank_53x31.png")
        self.assertEqual(replacements, [("/fake-run/random.png", "/fake-run/blank_53x31.png")])
        with raw_open(io.BytesIO(written["/fake-run/blank_53x31.png"])) as rgb:
            self.assertEqual(rgb.mode, "RGB")
            self.assertEqual(rgb.size, (53, 31))
            self.assertEqual(rgb.getextrema(), ((255, 255), (255, 255), (255, 255)))


if __name__ == "__main__":
    unittest.main()
