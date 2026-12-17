from __future__ import annotations

import importlib.util
import unittest
from types import SimpleNamespace

_HAS_MLX = importlib.util.find_spec("mlx") is not None
if _HAS_MLX:
    import mlx.core as mx
    from jevdistill.h2o_student import H2OStudent


@unittest.skipUnless(_HAS_MLX, "requires MLX; no model download")
class TestH2OLabelCache(unittest.TestCase):
    def setUp(self):
        self.st = H2OStudent.__new__(H2OStudent)
        self.st.model = SimpleNamespace(training=False)
        self.st.label_ids = {"a": 7, "b": 4, "c": 1, "d": 9, "e": 2, "f": 0, "g": 5, "h": 8, "i": 6}
        self.st._label_cache = None
        w = mx.arange(12 * 64, dtype=mx.float32).reshape(12, 64) / 64
        qw, qs, qb = mx.quantize(w, group_size=64, bits=8)
        self.st.embed = SimpleNamespace(weight=qw, scales=qs, biases=qb, group_size=64, bits=8, mode="affine")

    @staticmethod
    def prep(ids):
        return {"label_ids": ids, "label_tok": mx.array(ids, dtype=mx.int32)}

    def compare(self, ids):
        p = self.prep(ids)
        actual = self.st._readout_rows(p, True)
        expected = self.st._readout_rows(p, False)
        self.assertEqual(actual.tolist(), expected.tolist())
        h = mx.arange(64, dtype=mx.float32) - 31.5
        self.assertEqual((actual @ h).tolist(), (expected @ h).tolist())
        return actual

    def test_reuses_exact_shape_for_each_supported_count(self):
        ids = tuple(self.st.label_ids.values())
        for n in (2, 4, 2, 3, 4, 8):
            first = self.compare(ids[:n])
            self.assertIs(first, self.st._readout_rows(self.prep(ids[:n]), True))
        self.assertEqual(set(self.st._label_cache[2]), {2, 3, 4, 8})

    def test_unexpected_orders_and_choice_counts_stay_uncached(self):
        ids = tuple(self.st.label_ids.values())
        for subset in (ids, ids[1:3], ids[1::-1], ids[:1] * 2):
            self.compare(subset)
            self.assertIsNone(self.st._label_cache)

    def test_changed_weights_and_training_invalidate(self):
        ids = tuple(self.st.label_ids.values())[:2]
        old = self.compare(ids)
        self.st.embed.biases = self.st.embed.biases + 1
        new = self.compare(ids)
        self.assertIsNot(old, new)
        self.assertNotEqual(old.tolist(), new.tolist())
        self.st.model.training = True
        self.compare(ids)
        self.assertIsNone(self.st._label_cache)

    def test_predict_is_identical_with_cache(self):
        ids = tuple(self.st.label_ids.values())[:4]
        h = mx.arange(5 * 64, dtype=mx.float32).reshape(1, 5, 64) / 64
        self.st.model.get_input_embeddings = lambda *_args: SimpleNamespace(inputs_embeds=h, position_ids=None)
        self.st.lm = SimpleNamespace(make_cache=lambda: object(), model=lambda *_args, **_kwargs: h)
        prep = dict(self.prep(ids), ids=[1, 2, 3, 4, 5], pixel_values=None, T=.75)
        baseline = self.st.predict(prep)
        self.assertIsNone(self.st._label_cache)
        for _ in range(3):
            self.assertEqual(self.st.predict(prep, use_label_cache=True), baseline)

    def test_over_budget_takes_normal_path(self):
        ids = tuple(self.st.label_ids.values())[:2]
        w = mx.arange(12 * 8192, dtype=mx.float32).reshape(12, 8192) / 64
        qw, qs, qb = mx.quantize(w, group_size=64, bits=8)
        self.st.embed = SimpleNamespace(weight=qw, scales=qs, biases=qb, group_size=64, bits=8, mode="affine")
        actual = self.st._readout_rows(self.prep(ids), True)
        self.assertEqual(actual.shape, (2, 8192))
        self.assertIsNone(self.st._label_cache)

    def test_no_cache_for_unquantized(self):
        ids = tuple(self.st.label_ids.values())[:2]
        self.st.embed = SimpleNamespace(weight=mx.zeros((12, 64), dtype=mx.float32))
        actual = self.compare(ids)
        self.assertEqual(actual.shape, (2, 64))
        self.assertIsNone(self.st._label_cache)
