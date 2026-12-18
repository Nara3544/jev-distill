"""train_h2o_student.py の既定値・指紋互換・StepTimer・CLI 検証の CPU オフラインテスト。"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
HAVE_MLX = importlib.util.find_spec("mlx") is not None


def load_train_mod():
    spec = importlib.util.spec_from_file_location("train_h2o_student", os.path.join(ROOT, "scripts", "train_h2o_student.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_ab_mod():
    spec = importlib.util.spec_from_file_location("check_h2o_a3_a4", os.path.join(ROOT, "scripts", "check_h2o_a3_a4.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXPECTED_TRAIN_ARG_KEYS = {
    "name",
    "model",
    "train",
    "screens",
    "screens_dev",
    "screens_holdout",
    "holdout",
    "dev_ja",
    "ja_eval",
    "best_tol",
    "sources",
    "licenses",
    "allow_tiers",
    "teacher_filter",
    "soft_margin",
    "mix",
    "grad_accum",
    "lr",
    "warmup",
    "rank",
    "scale",
    "lora_layers",
    "max_tokens",
    "max_image_tokens",
    "grad_checkpoint",
    "gold_ce",
    "ref_w",
    "img_gold",
    "img_ref",
    "replay_n",
    "image_n",
    "teacher_n",
    "dev_text_n",
    "dev_image_pairs",
    "clip",
    "seed",
}


class TrainCompatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_train_mod()

    def test_default_cli_args_unchanged(self):
        a = self.mod.build_parser().parse_args(["--name", "x"])
        self.assertTrue(a.grad_checkpoint)
        self.assertEqual(a.grad_checkpoint_skip_text_tokens, 0)
        self.assertFalse(a.dev_vision_cache)
        self.assertFalse(a.cache_labels)
        self.assertEqual(a.vision_disk_cache, "")
        self.assertEqual(a.vision_disk_cache_scope, "dev")
        self.assertEqual(a.vision_disk_cache_mib, 1024)
        self.assertEqual(a.vision_disk_cache_count, 2048)
        self.assertEqual(a.max_tokens, 1024)
        self.assertEqual(a.max_image_tokens, 1700)
        self.assertEqual(a.eval_every, 100)
        self.assertEqual(a.save_every, 50)

    def test_fingerprint_backward_compatible_with_v3_s4(self):
        parser = self.mod.build_parser()
        base_args = parser.parse_args([
            "--name", "v3-s4",
            "--sources", "aqua,cmexam,commonsenseqa,mathqa,medmcqa,qasc,winogrande",
        ])
        optin_args = parser.parse_args([
            "--name", "v3-s4",
            "--sources", "aqua,cmexam,commonsenseqa,mathqa,medmcqa,qasc,winogrande",
            "--grad-checkpoint-skip-text-tokens", "153",
            "--dev-vision-cache",
            "--cache-labels",
            "--vision-disk-cache", "/tmp/vc",
            "--vision-disk-cache-scope", "all",
            "--vision-disk-cache-mib", "512",
            "--vision-disk-cache-count", "100",
        ])
        cfg_base = {k: v for k, v in vars(base_args).items() if k != "resume"}
        cfg_optin = {k: v for k, v in vars(optin_args).items() if k != "resume"}
        fp_base = self.mod.build_fingerprint("m", {"teacher": "d"}, {"rank": 16}, cfg_base)
        fp_optin = self.mod.build_fingerprint("m", {"teacher": "d"}, {"rank": 16}, cfg_optin)
        self.assertEqual(fp_base, fp_optin)
        self.assertEqual(set(fp_base["train_args"]), EXPECTED_TRAIN_ARG_KEYS)

        # 本番 v3-s4 の fingerprint.json が手元にあればキーと既定値が完全一致することを確かめる
        s4_path = os.path.join(ROOT, "runs", "h2o-student", "v3-s4", "fingerprint.json")
        if os.path.exists(s4_path):
            with open(s4_path, encoding="utf-8") as f:
                s4_fp = json.load(f)
            self.assertEqual(fp_optin["train_args"], s4_fp["train_args"])

        # 学習の中身を変える引数（lr など）は指紋が変わる
        changed = parser.parse_args(["--name", "v3-s4", "--lr", "5e-5"])
        cfg_changed = {k: v for k, v in vars(changed).items() if k != "resume"}
        self.assertNotEqual(
            fp_base,
            self.mod.build_fingerprint("m", {"teacher": "d"}, {"rank": 16}, cfg_changed),
        )

    def test_step_timer_denominators_and_isolation(self):
        # 新規開始（step0=0）: step 1 は 1、step 10 は 9、step 20 は 10、最終 step 23 は 3 で割る
        t = self.mod.StepTimer(0)
        t.add_train(10.0)
        f1 = t.flush(1)
        self.assertEqual((f1["interval_steps"], f1["s_per_step"], f1["train_s"]), (1, 10.0, 10.0))

        for _ in range(9):
            t.add_train(20.0)
        # save や dev 評価が挟まっても s_per_step には混ざらない
        t.add_save(12.5)
        f10 = t.flush(10)
        self.assertEqual((f10["interval_steps"], f10["s_per_step"], f10["train_s"], f10["save_s"]), (9, 20.0, 180.0, 12.5))

        for _ in range(10):
            t.add_train(15.0)
        f20 = t.flush(20)
        self.assertEqual((f20["interval_steps"], f20["s_per_step"], f20["save_s"]), (10, 15.0, 0.0))

        for _ in range(3):
            t.add_train(12.0)
        f23 = t.flush(23)
        self.assertEqual((f23["interval_steps"], f23["s_per_step"]), (3, 12.0))

        # 再開（step0=45）: step 46 は 1、step 50 は 4
        t_res = self.mod.StepTimer(45)
        t_res.add_train(8.0)
        f46 = t_res.flush(46)
        self.assertEqual((f46["interval_steps"], f46["s_per_step"]), (1, 8.0))
        for _ in range(4):
            t_res.add_train(11.0)
        f50 = t_res.flush(50)
        self.assertEqual((f50["interval_steps"], f50["s_per_step"]), (4, 11.0))

    def test_negative_args_rejected_and_ab_script_help(self):
        r1 = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "train_h2o_student.py"),
             "--name", "x", "--grad-checkpoint-skip-text-tokens", "-1"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r1.returncode, 0)

        r2 = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "train_h2o_student.py"),
             "--name", "x", "--vision-disk-cache-mib", "-1"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r2.returncode, 0)

        r3 = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "check_h2o_a3_a4.py"), "--help"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r3.returncode, 0, r3.stderr)
        for flag in ("--mode", "--thresholds", "--dev-images", "--allow-concurrent"):
            self.assertIn(flag, r3.stdout)

    @unittest.skipUnless(HAVE_MLX, "mlx が無い")
    def test_ab_script_corrupt_helper_restricted_to_temp_namespace(self):
        import mlx.core as mx
        from jevdistill.vision_disk_cache import DiskFeatureCache, _NAMESPACE_DIR

        prev_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            ab = load_ab_mod()
            with tempfile.TemporaryDirectory() as d:
                temp_root = os.path.join(d, "temp_cache")
                ext_dir = os.path.join(d, "outside")
                os.makedirs(ext_dir, exist_ok=True)

                c = DiskFeatureCache(temp_root, max_bytes=1 << 20, max_count=8)
                k_good = "aa" + "0" * 62
                self.assertTrue(c.put(k_good, mx.ones((2, 4), dtype=mx.float32), grid=[[1, 2, 2]]))
                good_path = c.entry_path(k_good)

                # 1) temp_root 外・名前空間外のファイルは拒否
                outside_file = os.path.join(ext_dir, "model.safetensors")
                mx.save_safetensors(outside_file, {"w": mx.ones((2, 2))})
                with open(outside_file, "rb") as f:
                    outside_bytes = f.read()
                root_file = os.path.join(temp_root, "adapters.safetensors")
                mx.save_safetensors(root_file, {"w": mx.ones((2, 2))})
                with open(root_file, "rb") as f:
                    root_bytes = f.read()

                # 2) 名前空間内のシンボリックリンクと無関係 safetensors も拒否
                os.makedirs(os.path.join(temp_root, _NAMESPACE_DIR, "bb"), exist_ok=True)
                link_entry = c.entry_path("bb" + "1" * 62)
                os.symlink(outside_file, link_entry)
                foreign_entry = c.entry_path("bb" + "2" * 62)
                mx.save_safetensors(foreign_entry, {"w": mx.ones((2, 2))})
                with open(foreign_entry, "rb") as f:
                    foreign_bytes = f.read()

                for bad in (outside_file, root_file, link_entry, foreign_entry):
                    with self.assertRaises(ValueError, msg=bad):
                        ab._corrupt_temp_cache_file(temp_root, bad)

                with open(outside_file, "rb") as f:
                    self.assertEqual(f.read(), outside_bytes)
                with open(root_file, "rb") as f:
                    self.assertEqual(f.read(), root_bytes)
                with open(foreign_entry, "rb") as f:
                    self.assertEqual(f.read(), foreign_bytes)

                # 3) temp_root 配下の正規キャッシュエントリのみ破損処理が通る
                ab._corrupt_temp_cache_file(temp_root, good_path)
                with open(good_path, "rb") as f:
                    self.assertEqual(f.read(), b"CORRUPT_SAFETENSORS_HEADER")
        finally:
            mx.set_default_device(prev_dev)


if __name__ == "__main__":
    unittest.main()
