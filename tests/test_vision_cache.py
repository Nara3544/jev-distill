"""Offline contracts for frozen feature caching. No checkpoints or MLX required."""

from array import array
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from jevdistill.vision_cache import VisionFeatureCache, vision_feature_key


def block(size):
    return SimpleNamespace(nbytes=size)


class VisionCacheTests(unittest.TestCase):
    def test_reuses_and_evicts_least_recently_used(self):
        cache = VisionFeatureCache(max_entries=2, max_bytes=100)
        a, b, c = block(4), block(5), block(6)
        cache.put(b"a", a)
        cache.put(b"b", b)
        self.assertIs(cache.get(b"a"), a)
        cache.put(b"c", c)
        self.assertIsNone(cache.get(b"b"))
        self.assertIs(cache.get(b"a"), a)
        self.assertIs(cache.get(b"c"), c)
        self.assertEqual(cache.stats(), dict(
            max_entries=2, max_logical_bytes=100, entries=2, logical_bytes=10,
            peak_entries=2, peak_logical_bytes=10, hits=3, misses=1, evictions=1, oversize=0,
        ))

    def test_byte_limit_and_oversize_bypass(self):
        cache = VisionFeatureCache(256, 10)
        cache.put(b"a", block(3))
        cache.put(b"b", block(3))
        cache.put(b"c", block(4))
        self.assertEqual(cache.stats()["logical_bytes"], 10)
        cache.put(b"huge", block(11))
        self.assertEqual(cache.stats()["oversize"], 1)
        self.assertEqual(cache.stats()["entries"], 3)
        cache.put(b"d", block(8))
        self.assertEqual(cache.stats()["logical_bytes"], 8)
        self.assertEqual(cache.stats()["peak_logical_bytes"], 10)
        self.assertEqual(cache.stats()["evictions"], 3)

    def test_replacement_and_phase_reset(self):
        cache = VisionFeatureCache(1, 10)
        cache.put(b"a", block(5))
        cache.put(b"a", block(7))
        self.assertEqual(cache.stats()["entries"], 1)
        self.assertEqual(cache.stats()["logical_bytes"], 7)
        self.assertEqual(cache.stats()["evictions"], 0)
        cache.clear()
        self.assertEqual(cache.stats()["logical_bytes"], 0)
        self.assertEqual(cache.stats()["peak_logical_bytes"], 0)

    def test_zero_limit_or_missing_key_never_caches(self):
        for entries, size, key in ((0, 100, b"key"), (10, 0, b"key"), (10, 100, None)):
            with self.subTest(entries=entries, size=size, key=key):
                cache = VisionFeatureCache(entries, size)
                cache.put(key, block(10))
                self.assertIsNone(cache.get(key))
                self.assertEqual(cache.stats()["entries"], 0)
                self.assertEqual(cache.stats()["hits"], 0)
                self.assertEqual(cache.stats()["misses"], 0)

    def test_negative_limits_rejected(self):
        for entries, size in ((-1, 100), (10, -1)):
            with self.assertRaises(ValueError):
                VisionFeatureCache(entries, size)

    def test_key_depends_on_exact_pixel_buffers_and_grid(self):
        p, g = array("H", [1, 2, 3, 4]), array("i", [1, 2, 2])
        key = vision_feature_key(p, g)
        self.assertEqual(key, vision_feature_key(array("H", p), array("i", g)))
        self.assertNotEqual(key, vision_feature_key(array("H", [3, 4, 1, 2]), g))
        self.assertNotEqual(key, vision_feature_key(p, array("i", [1, 4, 1])))
        self.assertNotEqual(key, vision_feature_key(memoryview(p).cast("B"), g))
        self.assertNotEqual(key, vision_feature_key(memoryview(p).cast("B").cast("H", (2, 2)), g))
        self.assertIsNone(vision_feature_key(memoryview(p)[::2], g))
        self.assertIsNone(vision_feature_key([1, 2, 3, 4], g))


class CacheIntegrationContracts(unittest.TestCase):
    @staticmethod
    def _student():
        # Import the real Student without requiring MLX to be installed. Only the
        # small feature-cache surface is exercised; no fake engine quality claims.
        from importlib.util import module_from_spec, spec_from_file_location

        fake_core, fake_nn, fake_utils = (ModuleType("mlx." + name) for name in ("core", "nn", "utils"))
        fake_pkg = ModuleType("mlx")
        fake_pkg.core, fake_pkg.nn, fake_pkg.utils = fake_core, fake_nn, fake_utils
        fake_core.int32 = "i32"
        fake_core.array = lambda x, **_: x
        fake_core.stop_gradient = lambda x: x
        fake_core.eval = lambda _: None
        fake_utils.tree_flatten = lambda _: []
        spec = spec_from_file_location(
            "jevdistill.test_h2o_student", Path(__file__).resolve().parents[1] / "jevdistill" / "h2o_student.py",
        )
        mod = module_from_spec(spec)
        with patch.dict(sys.modules, {"mlx": fake_pkg, "mlx.core": fake_core, "mlx.nn": fake_nn, "mlx.utils": fake_utils}):
            spec.loader.exec_module(mod)
        student = mod.H2OStudent.__new__(mod.H2OStudent)
        student._vision_cache = VisionFeatureCache(256, 64)
        student.prompt = SimpleNamespace(image_prompt=lambda *_: ("prompt", ["left", "right"], ["A", "B"]),
                                         temperature_for=lambda *_: 1.0)
        student.label_ids = {"A": 1, "B": 2}
        student.max_pixels, student.min_pixels = 1024, 32

        def process(*, images, max_pixels, **kwargs):
            pv = array("f", [max_pixels, *images[0].getpixel((0, 0))])
            return {"input_ids": [[1, 2]], "pixel_values": pv, "image_grid_thw": array("i", [1, 1, 1])}

        def tower(pixels, grid):
            tower.calls += 1
            return SimpleNamespace(values=list(pixels) + list(grid), nbytes=32), None

        tower.calls = 0
        tower.patch_embed = SimpleNamespace(proj=SimpleNamespace(weight=SimpleNamespace(dtype="fp32")))
        student.processor = process
        student.model = SimpleNamespace(vision_tower=tower)
        fake_core.array = lambda x, **_: x if isinstance(x, list) else _Pixels(x)
        return student, tower

    def test_same_file_metadata_cannot_alias_features(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("requires the repo's Pillow dependency")
        student, tower = self._student()
        with TemporaryDirectory() as path:
            src = Path(path) / "test.bmp"
            alt = Path(path) / "alt.bmp"
            Image.new("RGB", (2, 2), (255, 0, 0)).save(src)
            row = {"q": {"type": "choice"}, "images": [str(src)]}
            original = student.prepare(row, cache_vision=True)
            red = student._image_features(original)
            self.assertIs(student._image_features(student.prepare(row, cache_vision=True)), red)
            self.assertEqual(tower.calls, 1)
            st = src.stat()
            Image.new("RGB", (2, 2), (0, 0, 255)).save(alt)
            os.utime(alt, ns=(st.st_atime_ns, st.st_mtime_ns))
            os.replace(alt, src)
            self.assertEqual(st.st_size, src.stat().st_size)
            self.assertEqual(st.st_mtime_ns, src.stat().st_mtime_ns)
            updated = student.prepare(row, cache_vision=True)
            blue = student._image_features(updated)
            self.assertNotEqual(original["image_key"], updated["image_key"])
            self.assertNotEqual(red.values, blue.values)
            self.assertEqual(tower.calls, 2)
            self.assertEqual(student._image_features(student.prepare(row, cache_vision=False)).values, blue.values)
            self.assertEqual(tower.calls, 3)

    def test_same_data_reuses_but_changed_processing_gets_new_key(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("requires the repo's Pillow dependency")
        student, tower = self._student()
        with TemporaryDirectory() as path:
            src, copy = Path(path) / "a.bmp", Path(path) / "b.bmp"
            Image.new("RGB", (2, 2), "red").save(src)
            copy.write_bytes(src.read_bytes())
            a = student.prepare({"q": {"type": "choice"}, "images": [str(src)]}, cache_vision=True)
            b = student.prepare({"q": {"type": "choice"}, "images": [str(copy)]}, cache_vision=True)
            self.assertEqual(a["image_key"], b["image_key"])
            self.assertIs(student._image_features(a), student._image_features(b))
            student.max_pixels //= 2
            c = student.prepare({"q": {"type": "choice"}, "images": [str(copy)]}, cache_vision=True)
            self.assertNotEqual(b["image_key"], c["image_key"])
            self.assertNotEqual(student._image_features(b).values, student._image_features(c).values)
            self.assertEqual(tower.calls, 2)


class _Pixels:
    def __init__(self, values):
        self.values = values

    def __iter__(self):
        return iter(self.values)

    def astype(self, _):
        return self
