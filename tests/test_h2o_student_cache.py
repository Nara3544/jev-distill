"""H2OStudent の画像特徴キャッシュと選択肢行キャッシュ。モデルは読まず、偽の画像塔と小さな埋め込みを CPU で使う。

mlx が無い環境（Linux の CI など）では丸ごと飛ばす。
"""
import importlib.util
import unittest
from types import SimpleNamespace

HAVE_MLX = importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("PIL") is not None


@unittest.skipUnless(HAVE_MLX, "mlx か Pillow が無い")
class StudentCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        cls.mx = mx
        cls._device = mx.default_device()
        mx.set_default_device(mx.cpu)  # 学習中の GPU を使わない

    @classmethod
    def tearDownClass(cls):
        cls.mx.set_default_device(cls._device)

    def student(self, count=4, budget=1 << 20):
        from jevdistill.feature_cache import FeatureCache
        from jevdistill.h2o_student import H2OStudent

        mx = self.mx
        st = object.__new__(H2OStudent)
        calls = []

        def tower(pv, grid):
            calls.append(1)
            return pv * 2, None

        tower.patch_embed = SimpleNamespace(proj=SimpleNamespace(weight=mx.zeros((1,), dtype=mx.float32)))
        st.model = SimpleNamespace(vision_tower=tower, training=False)
        st.processor = SimpleNamespace(image_processor=SimpleNamespace(to_dict=lambda: {"patch_size": 16}))
        st.min_pixels, st.max_pixels = 65536, 1638400
        st._vision_cache = FeatureCache(count, budget)
        st.embed = SimpleNamespace(weight=mx.arange(40, dtype=mx.float32).reshape(10, 4))
        st.cache_labels, st._labels, st._label_weights = False, {}, None
        return st, calls

    def prep(self, value=1.0, key=None):
        mx = self.mx
        return {"image_key": key, "pixel_values": mx.full((3, 4), value), "grid": mx.array([[1, 2, 2]])}

    def test_source_key_hits_and_disabled_cache_skips_hashing(self):
        from PIL import Image

        st, calls = self.student()
        im = Image.new("RGB", (16, 8), (1, 2, 3))
        key = st._vision_source_key([im])
        self.assertIsNotNone(key)
        self.assertEqual(key, st._vision_source_key([im.copy()]))
        a = st._image_features(self.prep(key=key))
        b = st._image_features(self.prep(key=key))
        self.assertIs(a, b)
        self.assertEqual((len(calls), st._vision_cache.hits, st._vision_cache.misses), (1, 1, 1))

        st, calls = self.student(count=0)
        self.assertIsNone(st._vision_source_key([im]))
        p = self.prep()
        st._image_features(p)
        st._image_features(p)
        self.assertIsNone(p["image_key"])
        self.assertEqual((len(calls), st._vision_cache.misses), (2, 0))

    def test_fallback_key_from_processor_output(self):
        st, calls = self.student()
        p, q = self.prep(1.0), self.prep(1.0)
        st._image_features(p)
        st._image_features(q)
        self.assertIsNotNone(p["image_key"])
        self.assertEqual(len(calls), 1)
        st._image_features(self.prep(2.0))  # 画素が違えば別の特徴
        self.assertEqual(len(calls), 2)

    def test_budget_bounds_features(self):
        st, calls = self.student(count=8, budget=3 * 4 * 4)  # float32 の 3x4 を1件だけ
        for v in (1.0, 2.0, 1.0):
            st._image_features(self.prep(v))
        self.assertEqual(len(calls), 3)
        self.assertEqual(st._vision_cache.stats()["count"], 1)

    def test_label_rows_cache_invalidation(self):
        mx = self.mx
        st, _ = self.student()
        prep = {"label_key": (1, 2), "label_tok": mx.array([1, 2], dtype=mx.int32)}
        plain = st.label_rows(prep)
        self.assertEqual(st._labels, {})  # 既定は無効
        st.cache_labels = True
        a = st.label_rows(prep)
        self.assertIs(a, st.label_rows(prep))
        self.assertTrue(mx.array_equal(a, plain))
        st.embed = SimpleNamespace(weight=st.embed.weight + 1)  # 重みの差し替え
        b = st.label_rows(prep)
        self.assertFalse(mx.array_equal(a, b))
        st.model.training = True
        st._labels.clear()
        st.label_rows(prep)
        self.assertEqual(st._labels, {})  # 学習中は覚えない
        st.model.training = False
        for i in range(40):
            st.label_rows({"label_key": (i % 10, i), "label_tok": mx.array([i % 10], dtype=mx.int32)})
        self.assertLessEqual(len(st._labels), 32)

    def test_quantized_label_rows_match_uncached(self):
        import mlx.nn as nn

        mx = self.mx
        st, _ = self.student()
        emb = nn.Embedding(8, 64)
        st.embed = nn.QuantizedEmbedding.from_embedding(emb, group_size=64, bits=8)
        prep = {"label_key": (3, 5), "label_tok": mx.array([3, 5], dtype=mx.int32)}
        plain = st.label_rows(prep)
        st.cache_labels = True
        st.label_rows(prep)
        self.assertTrue(mx.array_equal(plain, st.label_rows(prep)))


if __name__ == "__main__":
    unittest.main()
