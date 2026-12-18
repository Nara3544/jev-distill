"""A-1（jevdistill/delta_fast.py と scripts/check_delta_fast.py）の CPU オフラインテスト。

重みは一切読み込まず、全 MLX 計算を ``mx.cpu`` 上でのみ実行する。
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "models", "h2o-lightning-4b-8bit", "config.json")
sys.path.insert(0, ROOT)

HAVE_MLX = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("mlx_vlm") is not None
)
HAVE_CFG = os.path.exists(CFG)


def _load_check_mod():
    spec = importlib.util.spec_from_file_location(
        "check_delta_fast", os.path.join(ROOT, "scripts", "check_delta_fast.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAVE_MLX, "mlx / mlx_vlm が無い")
class _CPUOnlyTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        cls.mx = mx
        cls._prev_device = mx.default_device()
        mx.set_default_device(mx.cpu)
        assert mx.default_device() == mx.cpu

    @classmethod
    def tearDownClass(cls):
        cls.mx.set_default_device(cls._prev_device)

    def setUp(self):
        from jevdistill.delta_fast import disable_fast_delta

        disable_fast_delta()
        self.assertEqual(self.mx.default_device(), self.mx.cpu)

    def tearDown(self):
        from jevdistill.delta_fast import disable_fast_delta

        disable_fast_delta()


class TestDeltaFastOptIn(_CPUOnlyTestCase):
    def test_fresh_import_has_zero_side_effects(self):
        code = (
            "import sys; "
            f"sys.path.insert(0, {ROOT!r}); "
            "import jevdistill.delta_fast as df; "
            "st = df.get_fast_delta_status(); "
            "assert st['enabled'] is False, st; "
            "assert st['module_loaded'] is False, st; "
            "assert df.is_fast_delta_enabled() is False; "
            "assert df.disable_fast_delta() is False; "
            "print('OK')"
        )
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("OK", r.stdout)

    def test_enable_disable_idempotency_and_reversibility(self):
        import mlx_vlm.models.qwen3_5.gated_delta as gd

        from jevdistill.delta_fast import (
            disable_fast_delta,
            enable_fast_delta,
            get_fast_delta_status,
            is_fast_delta_enabled,
        )

        orig = gd._invert_unit_lower
        self.assertFalse(is_fast_delta_enabled())
        self.assertFalse(disable_fast_delta())

        st1 = enable_fast_delta(use_custom_vjp=True)
        self.assertTrue(st1["enabled"])
        self.assertEqual(st1["mode"], "block_custom_vjp")
        self.assertIsNot(gd._invert_unit_lower, orig)

        # モード切替と冪等性
        st2 = enable_fast_delta(use_custom_vjp=False)
        self.assertTrue(st2["enabled"])
        self.assertEqual(st2["mode"], "block_autograd")
        st3 = enable_fast_delta(use_custom_vjp=False)
        self.assertEqual(st3["mode"], "block_autograd")

        self.assertTrue(disable_fast_delta())
        self.assertFalse(is_fast_delta_enabled())
        self.assertIs(gd._invert_unit_lower, orig)
        self.assertFalse(disable_fast_delta())
        self.assertIsNone(get_fast_delta_status()["mode"])

    def test_context_nesting_and_exception_safety(self):
        import mlx_vlm.models.qwen3_5.gated_delta as gd

        from jevdistill.delta_fast import (
            fast_delta_context,
            get_fast_delta_status,
            is_fast_delta_enabled,
        )

        orig = gd._invert_unit_lower
        with fast_delta_context(enabled=True, use_custom_vjp=True) as s_outer:
            self.assertEqual(s_outer["mode"], "block_custom_vjp")
            self.assertTrue(is_fast_delta_enabled())
            with fast_delta_context(enabled=False) as s_mid:
                self.assertFalse(s_mid["enabled"])
                self.assertIs(gd._invert_unit_lower, orig)
                with fast_delta_context(enabled=True, use_custom_vjp=False) as s_in:
                    self.assertEqual(s_in["mode"], "block_autograd")
                self.assertIs(gd._invert_unit_lower, orig)
            self.assertEqual(get_fast_delta_status()["mode"], "block_custom_vjp")
        self.assertFalse(is_fast_delta_enabled())
        self.assertIs(gd._invert_unit_lower, orig)

        with self.assertRaises(RuntimeError):
            with fast_delta_context(enabled=True, use_custom_vjp=True):
                self.assertTrue(is_fast_delta_enabled())
                raise RuntimeError("boom")
        self.assertFalse(is_fast_delta_enabled())
        self.assertIs(gd._invert_unit_lower, orig)

    @unittest.skipUnless(HAVE_CFG, "models/h2o-lightning-4b-8bit/config.json が無い")
    def test_inspect_model_delta_path(self):
        from mlx_vlm.models.qwen3_5.config import TextConfig
        from mlx_vlm.models.qwen3_5.language import LanguageModel

        from jevdistill.delta_fast import fast_delta_context, inspect_model_delta_path

        with open(CFG, encoding="utf-8") as f:
            cfg = json.load(f)["text_config"]
        small = dict(
            cfg,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            vocab_size=64,
        )
        small["rope_parameters"] = dict(small.get("rope_parameters") or {})
        small["rope_parameters"]["mrope_section"] = [1, 1, 0]
        small.pop("quantization", None)

        lm = LanguageModel(TextConfig.from_dict(small))
        lm.train()
        d_train = inspect_model_delta_path(SimpleNamespace(lm=lm, model=lm))
        self.assertEqual(d_train["total_layers"], 4)
        self.assertEqual(d_train["linear_layers"], 3)
        self.assertEqual(d_train["full_attn_layers"], 1)
        self.assertTrue(d_train["training"])
        self.assertTrue(d_train["uses_qwen3_5_gated_delta"])
        self.assertFalse(d_train["fast_delta_enabled"])
        self.assertIn("gated_delta_chunked", d_train["expected_training_path"])

        with fast_delta_context(enabled=True, use_custom_vjp=True):
            d_fast = inspect_model_delta_path(lm)
            self.assertTrue(d_fast["fast_delta_enabled"])
            self.assertEqual(d_fast["fast_delta_mode"], "block_custom_vjp")

        lm.eval()
        d_eval = inspect_model_delta_path(lm)
        self.assertFalse(d_eval["training"])
        self.assertIn("gated_delta_kernel", d_eval["expected_training_path"])


class TestInvertUnitLower(_CPUOnlyTestCase):
    def test_analytical_2x2_and_3x3_positive_sign(self):
        mx = self.mx
        from jevdistill.delta_fast import invert_unit_lower_fast

        # I + A (正符号) の確認: [[1, 0], [a, 1]]^{-1} = [[1, 0], [-a, 1]]
        T2 = mx.array([[1.0, 0.0], [2.5, 1.0]], dtype=mx.float32)
        y2 = invert_unit_lower_fast(T2, 2, use_custom_vjp=True)
        mx.eval(y2)
        expected2 = mx.array([[1.0, 0.0], [-2.5, 1.0]], dtype=mx.float32)
        self.assertTrue(mx.allclose(y2, expected2, atol=1e-7, rtol=1e-7).item())

        # [[1, 0, 0], [a, 1, 0], [b, c, 1]]^{-1} = [[1, 0, 0], [-a, 1, 0], [a*c - b, -c, 1]]
        a, b, c = 1.5, -0.75, 2.0
        T3 = mx.array(
            [[1.0, 0.0, 0.0], [a, 1.0, 0.0], [b, c, 1.0]], dtype=mx.float32
        )
        y3 = invert_unit_lower_fast(T3, 3, use_custom_vjp=True)
        mx.eval(y3)
        expected3 = mx.array(
            [[1.0, 0.0, 0.0], [-a, 1.0, 0.0], [a * c - b, -c, 1.0]],
            dtype=mx.float32,
        )
        self.assertTrue(mx.allclose(y3, expected3, atol=1e-6, rtol=1e-6).item())

    def test_boundary_sizes_fwd_and_grad(self):
        mx = self.mx
        import mlx_vlm.models.qwen3_5.gated_delta as gd

        from jevdistill.delta_fast import invert_unit_lower_fast

        mx.random.seed(1)
        for c_size in (0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65):
            T = mx.eye(c_size, dtype=mx.float32) + mx.tril(
                mx.random.normal((2, c_size, c_size), dtype=mx.float32) * 0.15, -1
            )
            W = mx.random.normal((2, c_size, c_size), dtype=mx.float32)
            mx.eval(T, W)

            y_auto = invert_unit_lower_fast(T, c_size, use_custom_vjp=False)
            y_vjp = invert_unit_lower_fast(T, c_size, use_custom_vjp=True)
            g_auto = mx.grad(
                lambda x: (invert_unit_lower_fast(x, c_size, use_custom_vjp=False) * W).sum()
            )(T)
            g_vjp = mx.grad(
                lambda x: (invert_unit_lower_fast(x, c_size, use_custom_vjp=True) * W).sum()
            )(T)
            mx.eval(y_auto, y_vjp, g_auto, g_vjp)

            self.assertEqual(y_vjp.shape, T.shape)
            self.assertEqual(g_vjp.shape, T.shape)
            if c_size >= 1:
                y_orig = gd._invert_unit_lower(T, c_size)
                g_orig = mx.grad(
                    lambda x: (gd._invert_unit_lower(x, c_size) * W).sum()
                )(T)
                mx.eval(y_orig, g_orig)
                self.assertTrue(
                    mx.allclose(y_orig, y_auto, atol=1e-5, rtol=1e-4).item(),
                    f"C={c_size} autograd fwd",
                )
                self.assertTrue(
                    mx.allclose(y_orig, y_vjp, atol=1e-5, rtol=1e-4).item(),
                    f"C={c_size} custom_vjp fwd",
                )
                self.assertTrue(
                    mx.allclose(g_orig, g_auto, atol=5e-5, rtol=1e-4).item(),
                    f"C={c_size} autograd grad",
                )
                self.assertTrue(
                    mx.allclose(g_orig, g_vjp, atol=5e-5, rtol=1e-4).item(),
                    f"C={c_size} custom_vjp grad",
                )

    def test_batch_shapes_including_zero_batch(self):
        mx = self.mx
        import mlx_vlm.models.qwen3_5.gated_delta as gd

        from jevdistill.delta_fast import invert_unit_lower_fast

        mx.random.seed(2)
        for shape in ((16, 16), (3, 17, 17), (1, 4, 2, 16, 16), (0, 16, 16), (1, 2, 0, 16, 16)):
            c_size = shape[-1]
            T = mx.eye(c_size, dtype=mx.float32) + mx.tril(
                mx.random.normal(shape, dtype=mx.float32) * 0.1, -1
            )
            W = mx.random.normal(shape, dtype=mx.float32)
            mx.eval(T, W)
            y_vjp = invert_unit_lower_fast(T, c_size, use_custom_vjp=True)
            g_vjp = mx.grad(
                lambda x: (invert_unit_lower_fast(x, c_size, use_custom_vjp=True) * W).sum()
            )(T)
            mx.eval(y_vjp, g_vjp)
            self.assertEqual(y_vjp.shape, shape)
            self.assertEqual(g_vjp.shape, shape)
            if 0 not in shape:
                y_orig = gd._invert_unit_lower(T, c_size)
                g_orig = mx.grad(
                    lambda x: (gd._invert_unit_lower(x, c_size) * W).sum()
                )(T)
                mx.eval(y_orig, g_orig)
                self.assertTrue(mx.allclose(y_orig, y_vjp, atol=1e-5, rtol=1e-4).item())
                self.assertTrue(mx.allclose(g_orig, g_vjp, atol=5e-5, rtol=1e-4).item())

    def test_ignores_diagonal_and_upper_triangle_in_fwd_and_bwd(self):
        mx = self.mx
        import mlx_vlm.models.qwen3_5.gated_delta as gd

        from jevdistill.delta_fast import invert_unit_lower_fast

        mx.random.seed(3)
        C = 17
        T_dirty = mx.random.normal((2, C, C), dtype=mx.float32) * 0.4 + mx.eye(C) * 4.0
        T_clean = mx.eye(C, dtype=mx.float32) + mx.tril(T_dirty, -1)
        W = mx.random.normal((2, C, C), dtype=mx.float32)
        mx.eval(T_dirty, T_clean, W)

        y_orig = gd._invert_unit_lower(T_dirty, C)
        y_fast = invert_unit_lower_fast(T_dirty, C, use_custom_vjp=True)
        y_clean = invert_unit_lower_fast(T_clean, C, use_custom_vjp=True)
        g_orig = mx.grad(lambda x: (gd._invert_unit_lower(x, C) * W).sum())(T_dirty)
        g_fast = mx.grad(
            lambda x: (invert_unit_lower_fast(x, C, use_custom_vjp=True) * W).sum()
        )(T_dirty)
        mx.eval(y_orig, y_fast, y_clean, g_orig, g_fast)

        self.assertTrue(mx.allclose(y_orig, y_fast, atol=1e-5, rtol=1e-4).item())
        self.assertTrue(mx.allclose(y_fast, y_clean, atol=1e-7, rtol=1e-7).item())
        self.assertTrue(mx.allclose(g_orig, g_fast, atol=5e-5, rtol=1e-4).item())
        # 対角と上三角の勾配は厳密に 0
        upper_and_diag = mx.triu(g_fast, 0)
        mx.eval(upper_and_diag)
        self.assertEqual(mx.max(mx.abs(upper_and_diag)).item(), 0.0)

    def test_dtype_contracts(self):
        mx = self.mx
        import mlx_vlm.models.qwen3_5.gated_delta as gd

        from jevdistill.delta_fast import invert_unit_lower_fast

        mx.random.seed(4)
        C = 17
        base = mx.eye(C, dtype=mx.float32) + mx.tril(
            mx.random.normal((2, C, C), dtype=mx.float32) * 0.1, -1
        )
        W = mx.random.normal((2, C, C), dtype=mx.float32)
        for dt in (mx.bfloat16, mx.float16, mx.float32, mx.float64):
            T = base.astype(dt)
            y_fast = invert_unit_lower_fast(T, C, use_custom_vjp=True)
            g_fast = mx.grad(
                lambda x: (invert_unit_lower_fast(x, C, use_custom_vjp=True) * W.astype(mx.float64 if dt == mx.float64 else mx.float32)).sum()
            )(T)
            mx.eval(y_fast, g_fast)
            expected_out_dt = mx.float64 if dt == mx.float64 else mx.float32
            self.assertEqual(y_fast.dtype, expected_out_dt)
            self.assertEqual(g_fast.dtype, dt)
            if dt != mx.float64:
                y_orig = gd._invert_unit_lower(T, C)
                g_orig = mx.grad(
                    lambda x: (gd._invert_unit_lower(x, C) * W).sum()
                )(T)
                mx.eval(y_orig, g_orig)
                self.assertEqual(y_orig.dtype, y_fast.dtype)
                self.assertEqual(g_orig.dtype, g_fast.dtype)
                self.assertTrue(mx.allclose(y_orig, y_fast, atol=1e-5, rtol=1e-4).item())
                self.assertTrue(
                    mx.allclose(
                        g_orig.astype(mx.float32),
                        g_fast.astype(mx.float32),
                        atol=5e-3 if dt != mx.float32 else 5e-5,
                        rtol=1e-2 if dt != mx.float32 else 1e-4,
                    ).item()
                )

    def test_custom_vjp_matches_float64_central_finite_difference(self):
        mx = self.mx
        from jevdistill.delta_fast import invert_unit_lower_fast

        mx.random.seed(5)
        for C in (8, 17):
            T = mx.eye(C, dtype=mx.float64) + mx.tril(
                mx.random.normal((C, C), dtype=mx.float32).astype(mx.float64) * 0.15, -1
            )
            W = mx.random.normal((C, C), dtype=mx.float32).astype(mx.float64)
            mx.eval(T, W)

            g_vjp = mx.grad(
                lambda x: (invert_unit_lower_fast(x, C, use_custom_vjp=True) * W).sum()
            )(T)
            mx.eval(g_vjp)

            eps = 1e-6
            max_err = 0.0
            for i in range(C):
                for j in range(C):
                    if i <= j:
                        self.assertEqual(float(g_vjp[i, j].item()), 0.0)
                        continue
                    basis = mx.zeros((C, C), dtype=mx.float64)
                    # 1 要素のみ eps 摂動
                    idx_mask = (mx.arange(C)[:, None] == i) & (mx.arange(C)[None, :] == j)
                    delta = mx.where(idx_mask, eps, 0.0).astype(mx.float64)
                    fp = (invert_unit_lower_fast(T + delta, C, use_custom_vjp=True) * W).sum()
                    fm = (invert_unit_lower_fast(T - delta, C, use_custom_vjp=True) * W).sum()
                    mx.eval(fp, fm)
                    fd = (float(fp.item()) - float(fm.item())) / (2.0 * eps)
                    max_err = max(max_err, abs(fd - float(g_vjp[i, j].item())))
            self.assertLess(max_err, 1e-7, f"C={C} finite diff err={max_err}")

    def test_invalid_inputs_raise_value_error(self):
        mx = self.mx
        from jevdistill.delta_fast import invert_unit_lower_fast

        with self.assertRaises(ValueError):
            invert_unit_lower_fast(mx.ones((4,)), 4)
        with self.assertRaises(ValueError):
            invert_unit_lower_fast(mx.ones((2, 3, 4)), 4)
        with self.assertRaises(ValueError):
            invert_unit_lower_fast(mx.ones((4, 4)), 3)
        with self.assertRaises(ValueError):
            invert_unit_lower_fast(mx.ones((4, 4)), -1)
        with self.assertRaises(ValueError):
            invert_unit_lower_fast(mx.ones((1, 1)), True)


class TestNumericalStability(_CPUOnlyTestCase):
    def test_extreme_and_ill_conditioned_regimes(self):
        mx = self.mx
        import mlx_vlm.models.qwen3_5.gated_delta as gd

        from jevdistill.delta_fast import invert_unit_lower_fast

        mx.random.seed(42)
        C = 64
        eye = mx.eye(C, dtype=mx.float32)
        sl = mx.tril(mx.ones((C, C), dtype=mx.float32), -1)
        lower_incl = mx.tril(mx.ones((C, C), dtype=mx.float32), 0)

        def build_A(k, beta, g):
            lcg = mx.cumsum(mx.log(mx.clip(g, 1e-6, 1.0)), axis=-1)
            diff = mx.where(lower_incl > 0, lcg[..., :, None] - lcg[..., None, :], -1e30)
            dr = mx.exp(diff)
            return beta[..., :, None] * dr * (k @ mx.swapaxes(k, -1, -2)) * sl

        k0 = mx.random.normal((1, 2, 1, 1, 128))
        k_corr4 = k0 + 1e-4 * mx.random.normal((1, 2, 1, C, 128))
        k_corr4 = k_corr4 / mx.sqrt((k_corr4 * k_corr4).sum(axis=-1, keepdims=True) + 1e-6)
        T_corr4 = eye + build_A(
            k_corr4, mx.full((1, 2, 1, C), 0.99), mx.full((1, 2, 1, C), 0.999)
        )

        T_identical = eye + sl
        idx = mx.arange(C)
        T_alt = eye + ((-1.0) ** (idx[:, None] - idx[None, :])).astype(mx.float32) * sl

        # g=0.0 -> clip(1e-6)
        k_rand = mx.random.normal((1, 2, 1, C, 128))
        k_rand = k_rand / mx.sqrt((k_rand * k_rand).sum(axis=-1, keepdims=True) + 1e-6)
        T_g0 = eye + build_A(
            k_rand, mx.full((1, 2, 1, C), 0.9), mx.zeros((1, 2, 1, C), dtype=mx.float32)
        )
        T_b0 = eye + build_A(
            k_rand, mx.zeros((1, 2, 1, C), dtype=mx.float32), mx.full((1, 2, 1, C), 0.95)
        )
        # 高条件数（|Tinv|_F ~ 5.3e4）
        T_cond = eye + mx.tril(mx.full((C, C), -0.2, dtype=mx.float32), -1)

        for name, T in (
            ("corr_1e-4", T_corr4),
            ("identical", T_identical),
            ("alternating", T_alt),
            ("g_zero_clip", T_g0),
            ("beta_zero", T_b0),
            ("const_-0.2", T_cond),
        ):
            W = mx.random.normal(T.shape, dtype=mx.float32)
            mx.eval(T, W)
            gt64 = mx.linalg.tri_inv(T.astype(mx.float64), upper=False)
            y_orig = gd._invert_unit_lower(T, C)
            y_fast = invert_unit_lower_fast(T, C, use_custom_vjp=True)
            g_orig = mx.grad(lambda x: (gd._invert_unit_lower(x, C) * W).sum())(T)
            g_fast = mx.grad(
                lambda x: (invert_unit_lower_fast(x, C, use_custom_vjp=True) * W).sum()
            )(T)
            mx.eval(gt64, y_orig, y_fast, g_orig, g_fast)

            self.assertTrue(mx.all(mx.isfinite(y_fast)).item(), name)
            self.assertTrue(mx.all(mx.isfinite(g_fast)).item(), name)
            rel_gt = float(
                mx.linalg.norm(y_fast.astype(mx.float64) - gt64)
                / mx.maximum(mx.linalg.norm(gt64), 1e-30)
            )
            self.assertLess(rel_gt, 1e-5, f"{name} rel_gt={rel_gt}")
            rel_grad = float(
                mx.linalg.norm(g_fast - g_orig)
                / mx.maximum(mx.linalg.norm(g_orig), 1e-30)
            )
            self.assertLess(rel_grad, 1e-4, f"{name} rel_grad={rel_grad}")


class TestGatedDeltaChunked(_CPUOnlyTestCase):
    def test_seq_lengths_and_masked_batches_and_t1_isolation(self):
        mx = self.mx
        import mlx_vlm.models.qwen3_5.gated_delta as gd

        from jevdistill.delta_fast import fast_delta_context

        mx.random.seed(99)
        for B, T, Hk, Hv, D, use_mask in (
            (1, 2, 2, 4, 16, False),
            (1, 17, 2, 4, 16, False),
            (1, 63, 4, 8, 32, False),
            (1, 64, 4, 8, 32, False),
            (1, 65, 4, 8, 32, False),
            (1, 131, 4, 8, 32, False),
            (1, 70, 4, 4, 32, False),  # Hk == Hv
            (3, 100, 4, 8, 32, True),  # 並行短文バッチ化の左/右パディング
        ):
            q = (mx.random.normal((B, T, Hk, D)) * 0.2).astype(mx.bfloat16)
            k = (mx.random.normal((B, T, Hk, D)) * 0.2).astype(mx.bfloat16)
            v = (mx.random.normal((B, T, Hv, D)) * 0.2).astype(mx.bfloat16)
            g = mx.clip(mx.sigmoid(mx.random.normal((B, T, Hv)) + 2.0), 1e-4, 1.0)
            beta = mx.sigmoid(mx.random.normal((B, T, Hv))).astype(mx.bfloat16)
            state = mx.random.normal((B, Hv, D, D), dtype=mx.float32) * 0.05
            mask = None
            if use_mask:
                t_idx = mx.arange(T)[None, :]
                mask = mx.concatenate(
                    [t_idx >= 19, t_idx < 73, (t_idx >= 5) & (t_idx < 90)], axis=0
                )
            wy = mx.random.normal((B, T, Hv, D), dtype=mx.float32)
            ws = mx.random.normal((B, Hv, D, D), dtype=mx.float32)
            mx.eval(q, k, v, g, beta, state, wy, ws)

            def loss(qq, kk, vv, gg, bb, ss):
                y, sout = gd.gated_delta_chunked(qq, kk, vv, gg, bb, ss, mask=mask)
                return (y.astype(mx.float32) * wy).sum() + (sout * ws).sum()

            vg = mx.value_and_grad(loss, argnums=(0, 1, 2, 3, 4, 5))
            with fast_delta_context(enabled=False):
                y0, s0 = gd.gated_delta_chunked(q, k, v, g, beta, state, mask=mask)
                v0, gr0 = vg(q, k, v, g, beta, state)
                mx.eval(y0, s0, v0, gr0)
            with fast_delta_context(enabled=True, use_custom_vjp=True):
                y1, s1 = gd.gated_delta_chunked(q, k, v, g, beta, state, mask=mask)
                v1, gr1 = vg(q, k, v, g, beta, state)
                mx.eval(y1, s1, v1, gr1)

            self.assertEqual(y0.dtype, y1.dtype)
            self.assertEqual(s0.dtype, s1.dtype)
            self.assertTrue(
                mx.allclose(
                    y0.astype(mx.float32), y1.astype(mx.float32), atol=1e-4, rtol=1e-3
                ).item(),
                f"B={B} T={T}",
            )
            self.assertTrue(mx.allclose(s0, s1, atol=1e-5, rtol=1e-4).item())
            for nm, a, b in zip(("dq", "dk", "dv", "dg", "db", "dstate"), gr0, gr1):
                rel = float(
                    mx.linalg.norm((a - b).astype(mx.float32))
                    / mx.maximum(mx.linalg.norm(a.astype(mx.float32)), 1e-30)
                )
                self.assertLess(rel, 1e-3, f"B={B} T={T} {nm} rel={rel}")

        # gated_delta_update(T>1) と T==1 の分離確認
        B, T, Hk, Hv, D = 2, 75, 4, 8, 16
        q = (mx.random.normal((B, T, Hk, D)) * 0.2).astype(mx.bfloat16)
        k = (mx.random.normal((B, T, Hk, D)) * 0.2).astype(mx.bfloat16)
        v = (mx.random.normal((B, T, Hv, D)) * 0.2).astype(mx.bfloat16)
        a = (mx.random.normal((B, T, Hv)) * 0.2).astype(mx.bfloat16)
        b = (mx.random.normal((B, T, Hv)) * 0.2).astype(mx.bfloat16)
        A_log = mx.random.normal((Hv,), dtype=mx.float32) * 0.5
        dt_bias = mx.ones((Hv,), dtype=mx.bfloat16)
        mx.eval(q, k, v, a, b, A_log, dt_bias)

        with fast_delta_context(enabled=False):
            yu0, su0 = gd.gated_delta_update(q, k, v, a, b, A_log, dt_bias, use_kernel=False)
            mx.eval(yu0, su0)
        with fast_delta_context(enabled=True, use_custom_vjp=True):
            yu1, su1 = gd.gated_delta_update(q, k, v, a, b, A_log, dt_bias, use_kernel=False)
            mx.eval(yu1, su1)
        self.assertTrue(
            mx.allclose(
                yu0.astype(mx.float32), yu1.astype(mx.float32), atol=1e-4, rtol=1e-3
            ).item()
        )
        self.assertTrue(mx.allclose(su0, su1, atol=1e-5, rtol=1e-4).item())

        # T==1 は gated_delta_ops へ分岐し _invert_unit_lower を呼ばない
        with fast_delta_context(enabled=True, use_custom_vjp=True):
            with mock.patch.object(
                gd, "_invert_unit_lower", wraps=gd._invert_unit_lower
            ) as spy:
                y_t1, s_t1 = gd.gated_delta_update(
                    q[:, :1], k[:, :1], v[:, :1], a[:, :1], b[:, :1], A_log, dt_bias, use_kernel=False
                )
                mx.eval(y_t1, s_t1)
                self.assertEqual(spy.call_count, 0)


@unittest.skipUnless(HAVE_MLX and HAVE_CFG, "mlx / mlx_vlm / config.json が無い")
class TestMiniQwen35Integration(_CPUOnlyTestCase):
    def _build_mini_lm(self, *, bfloat16: bool = False, out_proj_only: bool = False):
        mx = self.mx
        import mlx.nn as nn
        from mlx_vlm.models.qwen3_5.config import TextConfig
        from mlx_vlm.models.qwen3_5.language import LanguageModel
        from mlx_vlm.trainer.peft import LoRALinear

        from jevdistill.h2o_student import LORA_KEYS_DEFAULT, _get, _set

        with open(CFG, encoding="utf-8") as f:
            cfg = json.load(f)["text_config"]
        small = dict(
            cfg,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            vocab_size=128,
        )
        rp = dict(small.get("rope_parameters") or {})
        if rp:
            rp["mrope_section"] = [1, 1, 0]
            small["rope_parameters"] = rp
        small.pop("quantization", None)

        lm = LanguageModel(TextConfig.from_dict(small))
        if bfloat16:
            # 本番と同じく A_log は float32 のまま、それ以外を bfloat16 へ
            lm.apply(
                lambda x: x.astype(mx.bfloat16) if isinstance(x, mx.array) else x
            )
            for blk in lm.model.layers:
                if blk.is_linear:
                    blk.linear_attn.A_log = blk.linear_attn.A_log.astype(mx.float32)
        lm.freeze()
        keys = ("linear_attn.out_proj",) if out_proj_only else LORA_KEYS_DEFAULT
        for blk in lm.model.layers:
            for key in keys:
                lin = _get(blk, key)
                if lin is not None and isinstance(lin, nn.Linear):
                    lora = LoRALinear.from_base(lin, r=4, scale=2.0)
                    lora.lora_b = (
                        mx.random.normal(lora.lora_b.shape) * 0.05
                    ).astype(lora.lora_a.dtype)
                    _set(blk, key, lora)
        lm.train()
        mx.eval(lm.parameters())
        return lm

    def test_mini_qwen3_5_lora_grad_parity_and_checkpoint(self):
        mx = self.mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten

        from jevdistill.delta_fast import fast_delta_context, is_fast_delta_enabled
        from jevdistill.h2o_student import H2OStudent

        mx.random.seed(11)
        lm = self._build_mini_lm(bfloat16=False)
        st = SimpleNamespace(lm=lm, model=lm)

        for B, S in ((1, 37), (1, 64), (1, 131), (2, 70)):
            emb = mx.random.normal((B, S, 64))
            pos = mx.broadcast_to(mx.arange(S)[None, None], (3, B, S))
            ids = mx.zeros((B, S), dtype=mx.int32)
            mx.eval(emb, pos, ids)

            for use_ckpt in (False, True):
                def loss_fn():
                    if use_ckpt:
                        h = H2OStudent._forward_checkpointed(st, emb, pos)
                    else:
                        h = lm.model(ids, inputs_embeds=emb, cache=None, position_ids=pos)
                    return h[:, -1].astype(mx.float32).sum()

                vg = nn.value_and_grad(lm, loss_fn)
                with fast_delta_context(enabled=False):
                    v0, g0 = vg()
                    mx.eval(v0, g0)
                with fast_delta_context(enabled=True, use_custom_vjp=True):
                    v1, g1 = vg()
                    v2, g2 = vg()
                    mx.eval(v1, g1, v2, g2)
                self.assertFalse(is_fast_delta_enabled())

                self.assertLess(abs(v0.item() - v1.item()), 1e-4)
                self.assertAlmostEqual(v1.item(), v2.item(), places=6)
                f0, f1, f2 = (
                    dict(tree_flatten(g0)),
                    dict(tree_flatten(g1)),
                    dict(tree_flatten(g2)),
                )
                self.assertEqual(set(f0), set(f1))
                for k in f0:
                    self.assertTrue(
                        mx.allclose(f0[k], f1[k], atol=1e-4, rtol=1e-3).item(),
                        f"B={B} S={S} ckpt={use_ckpt} {k}",
                    )
                    self.assertTrue(
                        mx.allclose(f1[k], f2[k], atol=1e-7, rtol=1e-7).item()
                    )

    def test_bfloat16_and_out_proj_only_no_tmat_grad(self):
        mx = self.mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten

        from jevdistill.delta_fast import fast_delta_context
        from jevdistill.h2o_student import H2OStudent

        mx.random.seed(12)
        lm_bf = self._build_mini_lm(bfloat16=True)
        st_bf = SimpleNamespace(lm=lm_bf, model=lm_bf)
        emb = (mx.random.normal((1, 70, 64)) * 0.2).astype(mx.bfloat16)
        pos = mx.broadcast_to(mx.arange(70)[None, None], (3, 1, 70))
        mx.eval(emb, pos)

        vg_bf = nn.value_and_grad(
            lm_bf, lambda: H2OStudent._forward_checkpointed(st_bf, emb, pos)[0, -1].astype(mx.float32).sum()
        )
        with fast_delta_context(enabled=False):
            v0, g0 = vg_bf()
            mx.eval(v0, g0)
        with fast_delta_context(enabled=True, use_custom_vjp=True):
            v1, g1 = vg_bf()
            mx.eval(v1, g1)
        self.assertLess(abs(v0.item() - v1.item()), 1e-3)
        f0, f1 = dict(tree_flatten(g0)), dict(tree_flatten(g1))
        for k in f0:
            self.assertTrue(
                mx.allclose(
                    f0[k].astype(mx.float32),
                    f1[k].astype(mx.float32),
                    atol=5e-3,
                    rtol=1e-2,
                ).item(),
                k,
            )

        # out_proj のみ学習（Tmat 側へ勾配を流さない場合も正常動作）
        lm_out = self._build_mini_lm(bfloat16=False, out_proj_only=True)
        st_out = SimpleNamespace(lm=lm_out, model=lm_out)
        emb_f32 = mx.random.normal((1, 70, 64))
        vg_out = nn.value_and_grad(
            lm_out, lambda: H2OStudent._forward_checkpointed(st_out, emb_f32, pos)[0, -1].sum()
        )
        with fast_delta_context(enabled=False):
            vo0, go0 = vg_out()
            mx.eval(vo0, go0)
        with fast_delta_context(enabled=True, use_custom_vjp=True):
            vo1, go1 = vg_out()
            mx.eval(vo1, go1)
        self.assertLess(abs(vo0.item() - vo1.item()), 1e-5)
        for k in dict(tree_flatten(go0)):
            self.assertTrue(
                mx.allclose(dict(tree_flatten(go0))[k], dict(tree_flatten(go1))[k], atol=1e-5, rtol=1e-4).item()
            )


class TestCheckScriptCLI(unittest.TestCase):
    def test_help_and_concurrent_training_guard(self):
        r = subprocess.run(
            [
                sys.executable,
                os.path.join(ROOT, "scripts", "check_delta_fast.py"),
                "--help",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        for flag in (
            "--mode",
            "--repeats",
            "--text-targets",
            "--image-targets",
            "--abort-gb",
            "--allow-concurrent",
        ):
            self.assertIn(flag, r.stdout)

        mod = _load_check_mod()
        args = mod.build_parser().parse_args(["--mode", "real-ab"])
        with mock.patch.object(mod, "_running_training_pids", return_value=[99999]):
            with self.assertRaises(SystemExit) as cm:
                mod.run_real_ab(args)
        self.assertIn("99999", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
