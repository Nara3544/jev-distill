"""A-2 短文マイクロバッチ化の CPU・重みなしテスト。"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CFG = os.path.join(ROOT, "models", "h2o-lightning-4b-8bit", "config.json")
HAVE_MLX = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("mlx_vlm") is not None
    and os.path.exists(CFG)
)


def _load_mod(name: str, rel_path: str):
    path = os.path.join(ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TextBatchPlanAndCompatTests(unittest.TestCase):
    def test_config_validation_and_eligibility(self):
        from jevdistill.text_batch import TextBatchConfig

        default_cfg = TextBatchConfig()
        self.assertEqual(default_cfg.batch_size, 1)
        self.assertFalse(default_cfg.enabled)

        cfg = TextBatchConfig(batch_size=4, max_tokens=256, max_padded_tokens=1024, max_pad_ratio=1.5)
        self.assertTrue(cfg.enabled)
        self.assertTrue(cfg.is_eligible({"pixel_values": None, "n_tokens": 1, "ids": [1]}))
        self.assertTrue(cfg.is_eligible({"pixel_values": None, "n_tokens": 256, "ids": [1] * 256}))
        self.assertFalse(cfg.is_eligible({"pixel_values": None, "n_tokens": 257, "ids": [1] * 257}))
        self.assertFalse(cfg.is_eligible({"pixel_values": None, "n_tokens": 0, "ids": []}))
        self.assertFalse(cfg.is_eligible({"pixel_values": object(), "n_tokens": 64, "ids": [1] * 64}))
        self.assertFalse(default_cfg.is_eligible({"pixel_values": None, "n_tokens": 64, "ids": [1] * 64}))

        for bad in (
            {"batch_size": 0},
            {"batch_size": -2},
            {"batch_size": True},
            {"max_tokens": -1},
            {"max_tokens": False},
            {"max_padded_tokens": -1},
            {"max_pad_ratio": -0.1},
            {"max_pad_ratio": 0.9},
            {"max_pad_ratio": float("nan")},
            {"max_pad_ratio": float("inf")},
            {"max_pad_ratio": True},
            {"sort_by_length": 1},
        ):
            with self.assertRaises(ValueError, msg=repr(bad)):
                TextBatchConfig(**bad)

    def test_pack_limits_stability_and_image_rejection(self):
        from jevdistill.text_batch import TextBatchConfig, pack_short_text_batches, partition_step_items

        def mk(idx: int, length: int, *, kind: str = "teacher", img: bool = False):
            return (
                kind,
                {
                    "id": idx,
                    "pixel_values": object() if img else None,
                    "n_tokens": length,
                    "ids": [10 + idx] * length,
                },
            )

        cfg = TextBatchConfig(batch_size=3, max_tokens=200, max_padded_tokens=180, max_pad_ratio=1.5)
        items = [
            mk(0, 100),
            mk(1, 20, kind="replay"),
            mk(2, 50),
            mk(3, 50, kind="replay"),
            mk(4, 22),
            mk(5, 190),  # 単体で max_padded_tokens (180) 超えだが落とさず singleton で残す
        ]
        packed_a = pack_short_text_batches(items, cfg)
        packed_b = pack_short_text_batches(items, cfg)
        # 再現性: 長さ順＋安定インデックス順で同じ分割になる
        ids_a = [[p["id"] for _k, p in mb] for mb in packed_a]
        ids_b = [[p["id"] for _k, p in mb] for mb in packed_b]
        self.assertEqual(ids_a, ids_b)
        self.assertEqual(sum(len(mb) for mb in packed_a), len(items))
        self.assertEqual(sorted(x for mb in ids_a for x in mb), list(range(len(items))))

        # 全ての B >= 2 マイクロバッチが 3 つの上限を厳守する
        for mb in packed_a:
            lens = [p["n_tokens"] for _k, p in mb]
            self.assertEqual(lens, sorted(lens))
            if len(mb) >= 2:
                padded = len(mb) * max(lens)
                real = sum(lens)
                self.assertLessEqual(len(mb), cfg.batch_size)
                self.assertLessEqual(padded, cfg.max_padded_tokens)
                self.assertLessEqual(padded / real, cfg.max_pad_ratio + 1e-9)

        # 長さ同じ (50) の安定順序
        flat_ids = [x for mb in ids_a for x in mb]
        self.assertLess(flat_ids.index(2), flat_ids.index(3))
        self.assertIn([5], ids_a)

        # 画像が紛れ込んだ場合は即座に拒否
        with self.assertRaises(ValueError):
            pack_short_text_batches([mk(0, 20, img=True)], cfg)

        # partition_step_items は画像と長文を singles に残す
        mixed = [mk(0, 30), mk(1, 300), mk(2, 30, kind="image", img=True), mk(3, 35, kind="replay")]
        singles, batches = partition_step_items(mixed, cfg)
        self.assertEqual([p["id"] for _k, p in singles], [1, 2])
        self.assertEqual([[p["id"] for _k, p in mb] for mb in batches], [[0, 3]])

    def test_train_cli_defaults_validation_and_fingerprint_compat(self):
        train_mod = _load_mod("train_h2o_student", os.path.join("scripts", "train_h2o_student.py"))
        parser = train_mod.build_parser()
        a_def = parser.parse_args(["--name", "x"])
        self.assertEqual(a_def.text_batch_size, 1)
        self.assertEqual(a_def.text_batch_max_tokens, 256)
        self.assertEqual(a_def.text_batch_max_padded_tokens, 1024)
        self.assertEqual(a_def.text_batch_max_pad_ratio, 1.5)

        a_opt = parser.parse_args([
            "--name", "v3-s4",
            "--sources", "aqua,cmexam,commonsenseqa,mathqa,medmcqa,qasc,winogrande",
            "--text-batch-size", "4",
            "--text-batch-max-tokens", "200",
            "--text-batch-max-padded-tokens", "768",
            "--text-batch-max-pad-ratio", "1.3",
        ])
        a_base = parser.parse_args([
            "--name", "v3-s4",
            "--sources", "aqua,cmexam,commonsenseqa,mathqa,medmcqa,qasc,winogrande",
        ])
        cfg_base = {k: v for k, v in vars(a_base).items() if k != "resume"}
        cfg_opt = {k: v for k, v in vars(a_opt).items() if k != "resume"}
        fp_base = train_mod.build_fingerprint("m", {"teacher": "d"}, {"rank": 16}, cfg_base)
        fp_opt = train_mod.build_fingerprint("m", {"teacher": "d"}, {"rank": 16}, cfg_opt)
        self.assertEqual(fp_base, fp_opt)

        s4_path = os.path.join(ROOT, "runs", "h2o-student", "v3-s4", "fingerprint.json")
        if os.path.exists(s4_path):
            with open(s4_path, encoding="utf-8") as f:
                s4_fp = json.load(f)
            self.assertEqual(fp_opt["train_args"], s4_fp["train_args"])

        # 不正な CLI 引数は拒否される
        for bad_args in (
            ["--name", "x", "--text-batch-size", "0"],
            ["--name", "x", "--text-batch-max-tokens", "-1"],
            ["--name", "x", "--text-batch-max-padded-tokens", "-1"],
            ["--name", "x", "--text-batch-max-pad-ratio", "0.8"],
        ):
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "scripts", "train_h2o_student.py"), *bad_args],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r.returncode, 0, bad_args)

        r_help = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "check_text_batch.py"), "--help"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        for flag in ("--mode", "--batch-sizes", "--max-tokens", "--max-padded-tokens", "--max-pad-ratio", "--allow-concurrent"):
            self.assertIn(flag, r_help.stdout)

    def test_sort_by_length_false_and_gpu_concurrency_guard(self):
        from unittest import mock
        from jevdistill.text_batch import TextBatchConfig, pack_short_text_batches

        items = [
            ("teacher", {"id": 0, "pixel_values": None, "n_tokens": 10, "ids": [1] * 10}),
            ("replay", {"id": 1, "pixel_values": None, "n_tokens": 30, "ids": [1] * 30}),
            ("teacher", {"id": 2, "pixel_values": None, "n_tokens": 11, "ids": [1] * 11}),
        ]
        cfg_nosort = TextBatchConfig(batch_size=3, max_tokens=64, max_padded_tokens=100, max_pad_ratio=0.0, sort_by_length=False)
        packed = pack_short_text_batches(items, cfg_nosort)
        self.assertEqual([[p["id"] for _k, p in mb] for mb in packed], [[0, 1, 2]])

        check_mod = _load_mod("check_text_batch_guard", os.path.join("scripts", "check_text_batch.py"))
        fake_pgrep = SimpleNamespace(returncode=0, stdout="999999\n")
        with mock.patch.object(check_mod.subprocess, "run", return_value=fake_pgrep):
            self.assertEqual(check_mod._running_training_pids(), [999999])
            with mock.patch.object(sys, "argv", ["check_text_batch.py", "--mode", "gpu"]):
                with self.assertRaises(SystemExit) as ctx:
                    check_mod.main()
                self.assertIn("稼働中", str(ctx.exception))


@unittest.skipUnless(HAVE_MLX, "mlx / mlx_vlm / 手元の config が無い")
class TextBatchMLXCPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx
        from mlx_vlm.models.qwen3_5 import gated_delta as _gd
        from mlx_vlm.models.qwen3_5 import language as _qwen_lang  # noqa: F401

        cls.mx = mx
        cls._gd = _gd
        cls._prev_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        cls._orig_metal_kernel = mx.fast.metal_kernel
        gd_kernel_attrs = (
            "_gated_delta_kernel",
            "_gated_delta_kernel_masked",
            "_gated_delta_kernel_vec",
            "_gated_delta_kernel_vec_masked",
            "_gated_delta_kernel_packed",
            "_gated_delta_with_states_kernel",
            "_gated_delta_with_states_kernel_masked",
        )
        cls._orig_gd_kernels = {attr: getattr(_gd, attr, None) for attr in gd_kernel_attrs}
        cls.metal_calls = 0

        def forbid_metal(*_a, **_kw):
            cls.metal_calls += 1
            raise AssertionError("CPU テスト中に mx.fast.metal_kernel が呼ばれた")

        def forbid_gd_kernel(*_a, **_kw):
            cls.metal_calls += 1
            raise AssertionError("CPU テスト中に prebuilt Metal kernel が呼ばれた")

        mx.fast.metal_kernel = forbid_metal
        for attr in gd_kernel_attrs:
            if cls._orig_gd_kernels[attr] is not None:
                setattr(_gd, attr, forbid_gd_kernel)
        cls.check_mod = _load_mod("check_text_batch", os.path.join("scripts", "check_text_batch.py"))

    @classmethod
    def tearDownClass(cls):
        cls.mx.fast.metal_kernel = cls._orig_metal_kernel
        for attr, orig_val in cls._orig_gd_kernels.items():
            setattr(cls._gd, attr, orig_val)
        cls.mx.set_default_device(cls._prev_dev)

    def _seq_run(self, st, items, weights):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten, tree_map
        from jevdistill.h2o_student import distill_loss

        holder = {}

        def loss_fn():
            p = holder["prep"]
            z = st.label_logits(p, use_vision_cache=True)
            return distill_loss(z, p, **holder["w"])[0]

        vg = nn.value_and_grad(st.model, loss_fn)
        logits_out, losses_out, grads_sum = [], [], None
        for kind, prep in items:
            if prep.get("pixel_values") is not None:
                prep = dict(prep, frozen_image_features=st._image_features(prep))
            holder["prep"], holder["w"] = prep, weights[kind]
            z = st.label_logits(prep, use_vision_cache=True)
            loss, g = vg()
            mx.eval(z, loss, g)
            logits_out.append([float(x) for x in z.tolist()])
            losses_out.append(float(loss.item()))
            grads_sum = g if grads_sum is None else tree_map(lambda a, b: a + b, grads_sum, g)
            mx.eval(grads_sum)
        return logits_out, losses_out, dict(tree_flatten(grads_sum))

    def test_collate_tensors_and_resolve_pad(self):
        import mlx.core as mx
        from jevdistill.text_batch import collate_text_batch, resolve_pad_token_id

        st_ok = SimpleNamespace(
            embed=SimpleNamespace(weight=mx.zeros((128, 8))),
            tokenizer=SimpleNamespace(pad_token_id=7, eos_token_id=9),
        )
        self.assertEqual(resolve_pad_token_id(st_ok), 7)

        st_oob = SimpleNamespace(
            embed=SimpleNamespace(weight=mx.zeros((128, 8))),
            tokenizer=SimpleNamespace(pad_token_id=999, eos_token_id=12),
        )
        self.assertEqual(resolve_pad_token_id(st_oob), 12)

        st_none = SimpleNamespace(embed=SimpleNamespace(weight=mx.zeros((128, 8))), tokenizer=None)
        self.assertEqual(resolve_pad_token_id(st_none), 0)

        p0 = {"ids": [11, 12], "pixel_values": None}
        p1 = {"ids": [21, 22, 23, 24], "pixel_values": None}
        b = collate_text_batch([p0, p1], pad_token_id=5)
        self.assertEqual(b.input_ids.tolist(), [[11, 12, 5, 5], [21, 22, 23, 24]])
        self.assertEqual(b.valid_mask.tolist(), [[True, True, False, False], [True, True, True, True]])
        self.assertEqual(b.last_indices.tolist(), [1, 3])
        self.assertEqual(b.position_ids.shape, (3, 2, 4))
        self.assertEqual(b.position_ids.dtype, mx.int32)
        for axis in range(3):
            self.assertEqual(b.position_ids[axis].tolist(), [[0, 1, 0, 0], [0, 1, 2, 3]])
        self.assertEqual((b.lengths, b.max_len, b.real_tokens, b.padded_tokens, b.has_padding), ((2, 4), 4, 6, 8, True))

        with self.assertRaises(ValueError):
            collate_text_batch([])
        with self.assertRaises(ValueError):
            collate_text_batch([{"ids": [], "pixel_values": None}])
        with self.assertRaises(ValueError):
            collate_text_batch([{"ids": [1, 2], "pixel_values": object()}])

    def test_batch_matches_sequential_fp32_checkpoint_and_no_checkpoint(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from jevdistill.text_batch import TextBatchConfig, TextBatchRunner, batch_label_logits

        weights = {
            "teacher": {"w_teacher": 1.0, "w_gold": 0.1, "w_ref": 0.0},
            "replay": {"w_teacher": 0.0, "w_gold": 0.0, "w_ref": 1.0},
        }
        items = [
            self.check_mod._make_synth_prep(length=7, seed=1, n_opts=2, typ="noul", kind="replay"),
            self.check_mod._make_synth_prep(length=19, seed=2, n_opts=4, typ="choice", kind="teacher"),
            self.check_mod._make_synth_prep(length=64, seed=3, n_opts=5, typ="choice", kind="teacher"),
            self.check_mod._make_synth_prep(length=73, seed=4, n_opts=3, typ="choice", kind="replay"),
        ]
        for ckpt in (True, False):
            st = self.check_mod.build_small_cpu_student(grad_checkpoint=ckpt, seed=17)
            seq_z, seq_l, seq_g = self._seq_run(st, items, weights)

            z_list, _batch, used_ckpt = batch_label_logits(st, [p for _k, p in items])
            mx.eval(*z_list)
            self.assertEqual(used_ckpt, ckpt)
            bat_z = [[float(x) for x in z.tolist()] for z in z_list]
            for za, zb in zip(seq_z, bat_z):
                self.assertEqual(len(za), len(zb))
                for a, b in zip(za, zb):
                    self.assertAlmostEqual(a, b, places=5)

            runner = TextBatchRunner(st, TextBatchConfig(batch_size=4, max_tokens=256, max_padded_tokens=1024, max_pad_ratio=0.0))
            bat_l, bat_g_tree, meta = runner.value_and_grad(items, weights)
            self.assertEqual(meta["used_checkpoint"], ckpt)
            for la, lb in zip(seq_l, bat_l):
                self.assertAlmostEqual(la, lb, places=5)
            bat_g = dict(tree_flatten(bat_g_tree))
            self.assertEqual(set(seq_g), set(bat_g))
            for k in seq_g:
                self.assertTrue(mx.allclose(seq_g[k], bat_g[k], atol=1e-5, rtol=1e-4).item(), k)

    def test_bfloat16_finite_and_consistent(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from jevdistill.text_batch import TextBatchConfig, TextBatchRunner

        st = self.check_mod.build_small_cpu_student(dtype_str="bfloat16", grad_checkpoint=True, seed=23)
        weights = {
            "teacher": {"w_teacher": 1.0, "w_gold": 0.1, "w_ref": 0.0},
            "replay": {"w_teacher": 0.0, "w_gold": 0.0, "w_ref": 1.0},
        }
        items = [
            self.check_mod._make_synth_prep(length=9, seed=10, n_opts=3, typ="choice", kind="teacher"),
            self.check_mod._make_synth_prep(length=23, seed=11, n_opts=2, typ="noul", kind="replay"),
        ]
        _seq_z, seq_l, seq_g = self._seq_run(st, items, weights)
        runner = TextBatchRunner(st, TextBatchConfig(batch_size=2, max_tokens=128))
        bat_l, bat_g_tree, _meta = runner.value_and_grad(items, weights)
        bat_g = dict(tree_flatten(bat_g_tree))

        for la, lb in zip(seq_l, bat_l):
            self.assertTrue(mx.isfinite(mx.array(lb)).item())
            self.assertLess(abs(la - lb), 1e-2)
        for k in seq_g:
            self.assertTrue(mx.all(mx.isfinite(bat_g[k])).item(), k)
        rel, _mad = self.check_mod._grad_diff_stats(seq_g, bat_g)
        self.assertLess(rel, 1e-2)

    def test_causality_padding_invariance_and_real_last_extraction(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from jevdistill.text_batch import TextBatchConfig, TextBatchRunner, batch_label_logits

        st = self.check_mod.build_small_cpu_student(grad_checkpoint=True, seed=31)
        weights = {
            "teacher": {"w_teacher": 1.0, "w_gold": 0.1, "w_ref": 0.0},
            "zero": {"w_teacher": 0.0, "w_gold": 0.0, "w_ref": 0.0},
        }
        _, p0 = self.check_mod._make_synth_prep(length=5, seed=1, n_opts=4, kind="teacher")
        _, p1_a = self.check_mod._make_synth_prep(length=14, seed=2, n_opts=4, kind="teacher")
        _, p1_b = self.check_mod._make_synth_prep(length=14, seed=9, n_opts=4, kind="teacher")

        # 1) pad_token_id を 0 -> 77 に変えても logits と勾配が一致
        r0 = TextBatchRunner(st, TextBatchConfig(batch_size=2), pad_token_id=0)
        r77 = TextBatchRunner(st, TextBatchConfig(batch_size=2), pad_token_id=77)
        l0, g0, _ = r0.value_and_grad([("teacher", p0), ("teacher", p1_a)], weights)
        l77, g77, _ = r77.value_and_grad([("teacher", p0), ("teacher", p1_a)], weights)
        for a, b in zip(l0, l77):
            self.assertAlmostEqual(a, b, places=5)
        rel_pad, _ = self.check_mod._grad_diff_stats(dict(tree_flatten(g0)), dict(tree_flatten(g77)))
        self.assertLess(rel_pad, 1e-5)

        # 2) row 1 の入力を変えても row 0 の logits は不変、かつ row 1 重み 0 なら勾配も不変
        z_a, _, _ = batch_label_logits(st, [p0, p1_a])
        z_b, _, _ = batch_label_logits(st, [p0, p1_b])
        mx.eval(*z_a, *z_b)
        self.assertTrue(mx.allclose(z_a[0], z_b[0], atol=1e-5, rtol=1e-4).item())

        _, g_za, _ = r0.value_and_grad([("teacher", p0), ("zero", p1_a)], weights)
        _, g_zb, _ = r0.value_and_grad([("teacher", p0), ("zero", p1_b)], weights)
        rel_leak, _ = self.check_mod._grad_diff_stats(dict(tree_flatten(g_za)), dict(tree_flatten(g_zb)))
        self.assertLess(rel_leak, 1e-5)

        # 3) 実末尾 (L_i - 1) のみを取り出し、パディング末尾位置 (-1) を読んでいない証明
        short_ids = [12, 23, 34]
        long_ids = [12, 23, 34, 45, 56]
        p_short = dict(p0, ids=short_ids, n_tokens=3)
        p_short_with_pads = dict(p0, ids=short_ids + [77, 77], n_tokens=5)
        p_long = dict(p0, ids=long_ids, n_tokens=5)

        z_single = st.label_logits(p_short)
        z_padded_tail = st.label_logits(p_short_with_pads)
        z_batch, _, _ = batch_label_logits(st, [p_short, p_long], pad_token_id=77)
        mx.eval(z_single, z_padded_tail, *z_batch)
        self.assertTrue(mx.allclose(z_batch[0], z_single, atol=1e-5, rtol=1e-4).item())
        self.assertFalse(mx.allclose(z_batch[0], z_padded_tail, atol=1e-3, rtol=1e-3).item())

    def test_mixed_step_normalization_boundaries_and_a3_combo(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from jevdistill.text_batch import TextBatchConfig, TextBatchRunner, should_checkpoint_text_batch

        # scripts/check_text_batch.py の cpu 検証（混在ステップ + L=[1,1],[1,17],[16,16,16] + AdamW 更新一致）を実行
        res = self.check_mod.run_cpu_check(SimpleNamespace(skip_text_tokens=0))
        self.assertTrue(res["passed"])
        self.assertEqual(res["metal_kernel_calls"], 0)

        # A-3 + A-2 併用時のメモリ安全チェックポイント判定: B * S_pad > skip で再計算
        st = self.check_mod.build_small_cpu_student(grad_checkpoint=True, skip_text_tokens=20, seed=43)
        _, p_a = self.check_mod._make_synth_prep(length=10, seed=1, n_opts=4, kind="teacher")
        _, p_b = self.check_mod._make_synth_prep(length=11, seed=2, n_opts=4, kind="teacher")
        self.assertFalse(should_checkpoint_text_batch(st, [p_a], 10))       # 1 * 10 <= 20
        self.assertFalse(should_checkpoint_text_batch(st, [p_a, p_a], 10))  # 2 * 10 <= 20
        self.assertTrue(should_checkpoint_text_batch(st, [p_a, p_b], 11))   # 2 * 11 = 22 > 20

        weights = {"teacher": {"w_teacher": 1.0, "w_gold": 0.1, "w_ref": 0.0}}
        runner = TextBatchRunner(st, TextBatchConfig(batch_size=4, max_tokens=64))
        l1, g1, m1 = runner.value_and_grad([("teacher", p_a), ("teacher", p_a)], weights)
        l2, g2, m2 = runner.value_and_grad([("teacher", p_a), ("teacher", p_b)], weights)
        self.assertFalse(m1["used_checkpoint"])
        self.assertTrue(m2["used_checkpoint"])
        # 再計算有無に関わらず p_b 混在時の勾配も逐次と一致
        _, seq_l, seq_g = self._seq_run(st, [("teacher", p_a), ("teacher", p_b)], weights)
        for la, lb in zip(seq_l, l2):
            self.assertAlmostEqual(la, lb, places=5)
        rel, _ = self.check_mod._grad_diff_stats(seq_g, dict(tree_flatten(g2)))
        self.assertLess(rel, 1e-4)

        # 同じバッチの再実行が完全一致（再現性）
        l1_again, g1_again, _ = runner.value_and_grad([("teacher", p_a), ("teacher", p_a)], weights)
        self.assertEqual(l1, l1_again)
        rel_rep, _ = self.check_mod._grad_diff_stats(dict(tree_flatten(g1)), dict(tree_flatten(g1_again)))
        self.assertEqual(rel_rep, 0.0)

        # NonFiniteGuard.check_batch と flag_fn 相乗り検査
        import contextlib
        import io
        from jevdistill.train_guard import NonFiniteGuard, NonFiniteStop

        guard = NonFiniteGuard()
        guard.begin_step(1)
        ls_ok, g_ok_tree, meta_ok = runner.value_and_grad(
            [("teacher", p_a), ("teacher", p_b)],
            weights,
            flag_fn=guard.flag,
        )
        self.assertTrue(meta_ok["finite_ok"])
        batch_rows = [("teacher", {"id": "b0"}), ("teacher", {"id": "b1"})]
        guard.check_batch(1, batch_rows, ls_ok, g_ok_tree, grad_flag=meta_ok["finite_ok"])
        self.assertEqual([m["id"] for m in guard.micro], ["b0", "b1"])

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(NonFiniteStop) as cm_loss:
                guard.check_batch(2, batch_rows, [ls_ok[0], float("nan")], g_ok_tree, grad_flag=True)
        self.assertEqual((cm_loss.exception.record["where"], cm_loss.exception.record["id"]), ("loss", "b1"))

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(NonFiniteStop) as cm_grad:
                guard.check_batch(3, batch_rows, ls_ok, g_ok_tree, grad_flag=False)
        self.assertEqual(
            (cm_grad.exception.record["where"], cm_grad.exception.record["row_kind"]),
            ("grad", "text_batch"),
        )

        self.assertEqual(self.metal_calls, 0)


if __name__ == "__main__":
    unittest.main()
