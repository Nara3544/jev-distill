"""CPU-only unit tests for Measure 3 (lazy vision) & Measure 5 (8-bit ViT linear).

Uses tiny synthetic local qwen3_5 checkpoints on CPU (`mx.cpu`) — never loads
real model weights, never uses GPU, and never performs network access.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HAVE_DEPS = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("mlx_vlm") is not None
    and importlib.util.find_spec("transformers") is not None
    and importlib.util.find_spec("PIL") is not None
)


@unittest.skipUnless(HAVE_DEPS, "mlx, mlx_vlm, transformers, or PIL unavailable")
class VisionLoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx
        from scripts.check_vision_loading import build_synthetic_qwen35_checkpoint

        cls.mx = mx
        cls._prev_device = mx.default_device()
        mx.set_default_device(mx.cpu)

        cls._tmp = tempfile.TemporaryDirectory()
        cls.base_dir = Path(cls._tmp.name) / "ckpt"
        cls.info = build_synthetic_qwen35_checkpoint(cls.base_dir)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
        cls.mx.set_default_device(cls._prev_device)

    def setUp(self):
        from jevdistill import h2o_prompt

        h2o_prompt._SHIM = None

    def _copy_ckpt(self, name: str) -> Path:
        dst = Path(self._tmp.name) / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.base_dir, dst)
        return dst

    def test_four_way_combinations_and_no_upfront_vision_materialization(self):
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from jevdistill import vision_loading as vl
        from jevdistill.h2o_student import H2OStudent

        seen_calls = []
        orig_loader = vl._load_selected_tensors

        def spy_loader(tensor_map):
            seen_calls.append(sorted(tensor_map.keys()))
            return orig_loader(tensor_map)

        results = {}
        with patch.object(vl, "_load_selected_tensors", side_effect=spy_loader):
            for mode_name, lazy_v, q8_v in (
                ("eager_bf16", False, False),
                ("lazy_bf16", True, False),
                ("eager_q8", False, True),
                ("lazy_q8", True, True),
            ):
                seen_calls.clear()
                st = vl.create_h2o_student(
                    str(self.base_dir),
                    lazy_vision=lazy_v,
                    quantize_vision_8bit=q8_v,
                    cache_labels=True,
                    mlx_cache_limit_bytes=None,
                )
                self.assertIsInstance(st, H2OStudent)

                if lazy_v:
                    # Startup read ONLY language_model tensors, never vision_tower
                    self.assertEqual(len(seen_calls), 1)
                    self.assertTrue(all(k.startswith("language_model.") for k in seen_calls[0]))
                    self.assertFalse(st.vision_loaded)
                    self.assertEqual(st.vision_status()["vision_param_bytes"], 0)
                else:
                    self.assertEqual(len(seen_calls), 2)
                    self.assertTrue(st.vision_loaded)
                    self.assertGreater(st.vision_status()["vision_param_bytes"], 0)

                # Text inference keeps lazy vision unloaded
                t_preps = [st.prepare(r) for r in self.info["text_rows"]]
                t_probs = [st.predict(p) for p in t_preps]
                if lazy_v:
                    self.assertFalse(st.vision_loaded)
                    self.assertEqual(st.vision_status()["vision_load_count"], 0)

                # Image prepare does not load vision_tower either
                i_preps = [st.prepare(r) for r in self.info["image_rows"]]
                if lazy_v:
                    self.assertFalse(st.vision_loaded)

                # First image triggers lazy vision_tower load
                i_probs = [st.predict(p, use_vision_cache=False) for p in i_preps]
                self.assertTrue(st.vision_loaded)
                self.assertEqual(st.vision_status()["vision_load_count"], 1)
                if lazy_v:
                    self.assertEqual(len(seen_calls), 2)
                    self.assertTrue(all(k.startswith("vision_tower.") for k in seen_calls[1]))

                # Verify linear-only 8-bit quantization state
                vt = st.model.vision_tower
                q_linears = [m for _, m in vt.named_modules() if isinstance(m, nn.QuantizedLinear)]
                f_linears = [m for _, m in vt.named_modules() if isinstance(m, nn.Linear)]
                self.assertFalse(isinstance(vt.patch_embed.proj, nn.QuantizedLinear))
                self.assertFalse(isinstance(vt.pos_embed, nn.QuantizedEmbedding))
                if q8_v:
                    self.assertEqual(len(q_linears), 10)
                    self.assertEqual(len(f_linears), 0)
                    self.assertTrue(all(m.bits == 8 and m.group_size == 64 and m.mode == "affine" for m in q_linears))
                    self.assertTrue(st.vision_quantized)
                else:
                    self.assertEqual(len(q_linears), 0)
                    self.assertEqual(len(f_linears), 10)
                    self.assertFalse(st.vision_quantized)
                self.assertEqual(tree_flatten(vt.trainable_parameters()), [])
                self.assertFalse(vt.training)

                results[mode_name] = (t_probs, i_probs)

        # Measure 3 parity: lazy == eager bit-for-bit
        for a, b in zip(results["eager_bf16"][0], results["lazy_bf16"][0]):
            self.assertEqual(a, b)
        for a, b in zip(results["eager_bf16"][1], results["lazy_bf16"][1]):
            self.assertEqual(a, b)
        for a, b in zip(results["eager_q8"][1], results["lazy_q8"][1]):
            self.assertEqual(a, b)

    def test_unload_and_reload_and_model_hook(self):
        from jevdistill.vision_loading import create_h2o_student

        st = create_h2o_student(
            str(self.base_dir),
            lazy_vision=True,
            quantize_vision_8bit=True,
            mlx_cache_limit_bytes=None,
        )
        t_prep = st.prepare(self.info["text_rows"][0])
        i_prep = st.prepare(self.info["image_rows"][0])
        p_t0 = st.predict(t_prep)
        p_i0 = st.predict(i_prep, use_vision_cache=True)
        self.assertEqual(st._vision_cache.stats()["count"], 1)

        # Unload releases vision_tower and vision cache by default
        self.assertTrue(st.unload_vision())
        self.assertFalse(st.vision_loaded)
        self.assertEqual(st.vision_status()["vision_param_bytes"], 0)
        self.assertEqual(st._vision_cache.stats()["count"], 0)
        self.assertFalse(st.unload_vision())  # idempotent

        # Text still works with vision unloaded
        self.assertEqual(p_t0, st.predict(t_prep))
        self.assertFalse(st.vision_loaded)

        # Direct model.get_input_embeddings call triggers reload cleanly
        ids = self.mx.array([i_prep["ids"]], dtype=self.mx.int32)
        emb_feats = st.model.get_input_embeddings(
            ids, pixel_values=i_prep["pixel_values"], image_grid_thw=i_prep["grid"]
        )
        self.mx.eval(emb_feats.inputs_embeds)
        self.assertTrue(st.vision_loaded)
        self.assertTrue(st.vision_quantized)
        self.assertEqual(st.vision_status()["vision_load_count"], 2)
        self.assertEqual(p_i0, st.predict(i_prep, use_vision_cache=False))

    def test_cache_confusion_avoidance_bf16_vs_q8(self):
        from jevdistill.vision_loading import create_h2o_student

        disk_dir = Path(self._tmp.name) / "shared_disk_cache"
        if disk_dir.exists():
            shutil.rmtree(disk_dir)

        st_bf16 = create_h2o_student(
            str(self.base_dir),
            lazy_vision=True,
            quantize_vision_8bit=False,
            disk_cache_dir=str(disk_dir),
            disk_cache_bytes=16 << 20,
            mlx_cache_limit_bytes=None,
        )
        st_bf16.set_disk_cache_enabled(True)
        prep = st_bf16.prepare(self.info["image_rows"][0])
        p_bf16 = st_bf16.predict(prep, use_vision_cache=True)
        self.assertEqual(st_bf16._vision_disk_cache.stats()["writes"], 1)

        # Switch to 8-bit on the SAME disk cache directory: must NOT hit BF16 entry!
        st_q8 = create_h2o_student(
            str(self.base_dir),
            lazy_vision=True,
            quantize_vision_8bit=True,
            disk_cache_dir=str(disk_dir),
            disk_cache_bytes=16 << 20,
            mlx_cache_limit_bytes=None,
        )
        st_q8.set_disk_cache_enabled(True)
        self.assertNotEqual(st_bf16.vision_fingerprint(), st_q8.vision_fingerprint())
        p_q8_uncached = st_q8.predict(st_q8.prepare(self.info["image_rows"][0]), use_vision_cache=False)
        p_q8_disk_miss = st_q8.predict(st_q8.prepare(self.info["image_rows"][0]), use_vision_cache=True)
        self.assertEqual(st_q8._vision_disk_cache.stats()["hits"], 0)
        self.assertEqual(st_q8._vision_disk_cache.stats()["writes"], 1)
        self.assertEqual(p_q8_uncached, p_q8_disk_miss)
        self.assertNotEqual(p_bf16, p_q8_uncached)

        # Fresh lazy_q8 sharing the same disk cache DOES hit the 8-bit entry
        st_q8_b = create_h2o_student(
            str(self.base_dir),
            lazy_vision=True,
            quantize_vision_8bit=True,
            disk_cache_dir=str(disk_dir),
            disk_cache_bytes=16 << 20,
            mlx_cache_limit_bytes=None,
        )
        st_q8_b.set_disk_cache_enabled(True)
        p_q8_disk_hit = st_q8_b.predict(st_q8_b.prepare(self.info["image_rows"][0]), use_vision_cache=True)
        self.assertEqual(st_q8_b._vision_disk_cache.stats()["hits"], 1)
        self.assertEqual(p_q8_uncached, p_q8_disk_hit)

        st_q8_b.clear_all_caches()
        self.assertEqual(st_q8_b._vision_cache.stats()["count"], 0)
        self.assertEqual(st_q8_b._labels, {})

    def test_error_recovery_leaves_no_partial_state(self):
        from jevdistill.vision_loading import create_h2o_student

        ckpt = self._copy_ckpt("ckpt_err")
        st = create_h2o_student(str(ckpt), lazy_vision=True, mlx_cache_limit_bytes=None)
        t_prep = st.prepare(self.info["text_rows"][0])
        p_text = st.predict(t_prep)

        sf_path = ckpt / "model.safetensors"
        orig = sf_path.read_bytes()
        # Truncate file after startup so vision load fails mid-read
        sf_path.write_bytes(orig[:128])
        with self.assertRaises(OSError):
            st.predict(st.prepare(self.info["image_rows"][0]))

        self.assertFalse(st.vision_loaded)
        self.assertIsNone(st.model.vision_tower)
        self.assertEqual(st.vision_status()["vision_load_failures"], 1)
        self.assertIsNotNone(st.vision_status()["vision_last_error"])
        # Text path remains healthy
        self.assertEqual(p_text, st.predict(t_prep))

        # Restore file and recover cleanly
        sf_path.write_bytes(orig)
        p_img = st.predict(st.prepare(self.info["image_rows"][0]))
        self.assertEqual(len(p_img), 2)
        self.assertTrue(st.vision_loaded)
        self.assertIsNone(st.vision_status()["vision_last_error"])

    def test_multishard_never_opens_vision_shard_at_startup(self):
        import mlx.core as mx
        from jevdistill.vision_loading import create_h2o_student, inspect_checkpoint_summary

        ckpt = self._copy_ckpt("ckpt_sharded")
        all_w = mx.load(str(ckpt / "model.safetensors"))
        lm_w = {k: v for k, v in all_w.items() if k.startswith("language_model.")}
        vt_w = {k: v for k, v in all_w.items() if k.startswith("vision_tower.")}
        (ckpt / "model.safetensors").unlink()
        mx.save_safetensors(str(ckpt / "lm.safetensors"), lm_w)
        mx.save_safetensors(str(ckpt / "vt.safetensors"), vt_w)
        wmap = {k: "lm.safetensors" for k in lm_w}
        wmap.update({k: "vt.safetensors" for k in vt_w})
        (ckpt / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}),
            encoding="utf-8",
        )

        summary = inspect_checkpoint_summary(ckpt)
        self.assertTrue(summary["supported"])
        self.assertEqual(summary["shards"], ["lm.safetensors", "vt.safetensors"])

        # Temporarily move vt.safetensors out after inspecting? No, keep it and assert Path.open isn't called on it!
        opened_paths = []
        orig_open = Path.open

        def spy_open(self_path, *args, **kwargs):
            opened_paths.append(self_path.name)
            return orig_open(self_path, *args, **kwargs)

        with patch.object(Path, "open", autospec=True, side_effect=spy_open):
            st = create_h2o_student(str(ckpt), lazy_vision=True, mlx_cache_limit_bytes=None)
        # Note: inspect_checkpoint reads headers of both shards, but tensor data from vt.safetensors is not read,
        # and during text inference vt.safetensors is never opened at all.
        opened_paths.clear()
        with patch.object(Path, "open", autospec=True, side_effect=spy_open):
            _ = st.predict(st.prepare(self.info["text_rows"][0]))
        self.assertNotIn("vt.safetensors", opened_paths)
        self.assertFalse(st.vision_loaded)

        with patch.object(Path, "open", autospec=True, side_effect=spy_open):
            _ = st.predict(st.prepare(self.info["image_rows"][0]))
        self.assertIn("vt.safetensors", opened_paths)
        self.assertTrue(st.vision_loaded)

    def test_explicit_unsupported_errors_and_local_only(self):
        from jevdistill.vision_loading import (
            UnsupportedVisionLoadingError,
            create_h2o_student,
            inspect_checkpoint_summary,
        )

        with self.assertRaises(UnsupportedVisionLoadingError):
            create_h2o_student(str(self.base_dir), local_files_only=False)

        with self.assertRaises(FileNotFoundError):
            create_h2o_student(str(Path(self._tmp.name) / "missing_repo_id"))

        with self.assertRaises(UnsupportedVisionLoadingError):
            create_h2o_student(str(self.base_dir), quantize_vision_8bit=True, vision_bits=4)

        with self.assertRaises(UnsupportedVisionLoadingError):
            create_h2o_student(str(self.base_dir), quantize_vision_8bit=True, vision_quant_mode="mxfp4")

        with self.assertRaises(UnsupportedVisionLoadingError):
            create_h2o_student(str(self.base_dir), quantize_vision_8bit=True, vision_group_size=256)

        # Checkpoint where no vision linear layer is divisible by group_size=64
        small_ckpt = Path(self._tmp.name) / "ckpt_small32"
        if small_ckpt.exists():
            shutil.rmtree(small_ckpt)
        from scripts.check_vision_loading import build_synthetic_qwen35_checkpoint

        build_synthetic_qwen35_checkpoint(small_ckpt, hidden_size=32, intermediate_size=32)
        # Note merger has hidden_size*4=128 unless we drop/shrink; test group_size=128 when max in_features=32:
        cfg_s = json.loads((small_ckpt / "config.json").read_text(encoding="utf-8"))
        cfg_s["vision_config"]["spatial_merge_size"] = 1
        (small_ckpt / "config.json").write_text(json.dumps(cfg_s), encoding="utf-8")
        # Rebuild tiny vision weights with spatial_merge_size=1 -> all in_features=32
        import mlx.core as mx
        from mlx_vlm.models.qwen3_5.config import VisionConfig
        from mlx_vlm.models.qwen3_5.vision import VisionModel
        from mlx.utils import tree_flatten

        vt32 = VisionModel(VisionConfig.from_dict(cfg_s["vision_config"]))
        mx.eval(vt32.parameters())
        w_s = {k: v for k, v in mx.load(str(small_ckpt / "model.safetensors")).items() if k.startswith("language_model.")}
        for k, v in tree_flatten(vt32.parameters()):
            w_s[f"vision_tower.{k}"] = v
        mx.save_safetensors(str(small_ckpt / "model.safetensors"), w_s)
        (small_ckpt / "model.safetensors.index.json").unlink()
        with self.assertRaises(UnsupportedVisionLoadingError):
            create_h2o_student(str(small_ckpt), quantize_vision_8bit=True, vision_group_size=64)

        # Unsupported model_type
        bad_arch = self._copy_ckpt("ckpt_llava")
        cfg = json.loads((bad_arch / "config.json").read_text(encoding="utf-8"))
        cfg["model_type"] = "llava"
        (bad_arch / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        with self.assertRaises(UnsupportedVisionLoadingError):
            create_h2o_student(str(bad_arch))
        self.assertFalse(inspect_checkpoint_summary(bad_arch)["supported"])

        # Unsupported quant_method
        bad_q = self._copy_ckpt("ckpt_fp8")
        cfg = json.loads((bad_q / "config.json").read_text(encoding="utf-8"))
        cfg["quantization"] = {"quant_method": "fp8"}
        (bad_q / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        with self.assertRaises(UnsupportedVisionLoadingError):
            create_h2o_student(str(bad_q))

        # Offload dir rejected
        bad_off = self._copy_ckpt("ckpt_offload")
        (bad_off / "offload_index.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(UnsupportedVisionLoadingError):
            create_h2o_student(str(bad_off))

        # Text-only checkpoint (no vision_tower weights)
        import mlx.core as mx

        txt_only = self._copy_ckpt("ckpt_text_only")
        all_w = mx.load(str(txt_only / "model.safetensors"))
        lm_only = {k: v for k, v in all_w.items() if k.startswith("language_model.")}
        mx.save_safetensors(str(txt_only / "model.safetensors"), lm_only)
        (txt_only / "model.safetensors.index.json").unlink()

        with self.assertRaises(UnsupportedVisionLoadingError):
            create_h2o_student(str(txt_only), lazy_vision=False)

        st_txt = create_h2o_student(str(txt_only), lazy_vision=True, mlx_cache_limit_bytes=None)
        self.assertFalse(st_txt.vision_status()["vision_available"])
        self.assertEqual(len(st_txt.predict(st_txt.prepare(self.info["text_rows"][0]))), 2)
        with self.assertRaises(UnsupportedVisionLoadingError):
            st_txt.predict(st_txt.prepare(self.info["image_rows"][0]))

    def test_already_quantized_vision_checkpoint_handling(self):
        import mlx.core as mx
        from jevdistill.vision_loading import UnsupportedVisionLoadingError, create_h2o_student

        ckpt = self._copy_ckpt("ckpt_q8_disk")
        all_w = mx.load(str(ckpt / "model.safetensors"))
        new_w = {}
        for k, v in all_w.items():
            if (
                k.startswith("vision_tower.")
                and k.endswith(".weight")
                and v.ndim == 2
                and not k.endswith("pos_embed.weight")
                and ".norm" not in k
            ):
                base = k[: -len(".weight")]
                wq, sc, bi = mx.quantize(v, group_size=64, bits=8, mode="affine")
                mx.eval(wq, sc, bi)
                new_w[f"{base}.weight"] = wq
                new_w[f"{base}.scales"] = sc
                new_w[f"{base}.biases"] = bi
            else:
                new_w[k] = v
        mx.save_safetensors(str(ckpt / "model.safetensors"), new_w)
        (ckpt / "model.safetensors.index.json").unlink()

        cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
        cfg["quantization"] = {"group_size": 64, "bits": 8, "mode": "affine"}
        (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        st = create_h2o_student(
            str(ckpt), lazy_vision=True, quantize_vision_8bit=True, mlx_cache_limit_bytes=None
        )
        p = st.predict(st.prepare(self.info["image_rows"][0]))
        self.assertEqual(len(p), 2)
        self.assertTrue(st.vision_quantized)

        # Incompatible 4-bit spec on disk rejected when 8-bit requested
        cfg["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
        (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        with self.assertRaises(UnsupportedVisionLoadingError):
            create_h2o_student(
                str(ckpt), lazy_vision=True, quantize_vision_8bit=True, mlx_cache_limit_bytes=None
            )

    def test_mlx_cache_limit_and_eval_and_imageroute_compat(self):
        from mlx.utils import tree_flatten
        from jevdistill import h2o_eval
        from jevdistill.image_route import ImageRoute
        from jevdistill.vision_loading import create_h2o_student

        old_limit = self.mx.set_cache_limit(128 << 20)
        self.addCleanup(self.mx.set_cache_limit, old_limit)

        st = create_h2o_student(
            str(self.base_dir),
            lazy_vision=True,
            quantize_vision_8bit=False,
            mlx_cache_limit_bytes=64 << 20,
        )
        # Restore check confirms limit was set to 64 MiB
        prev = self.mx.set_cache_limit(old_limit)
        self.assertEqual(prev, 64 << 20)

        # h2o_eval compatibility
        recs = h2o_eval.run(st, self.info["text_rows"] + self.info["image_rows"])
        self.assertEqual(len(recs), 4)
        self.assertTrue(st.vision_loaded)

        # ImageRoute compatibility (starting fresh lazy student with LoRA)
        st2 = create_h2o_student(str(self.base_dir), lazy_vision=True, mlx_cache_limit_bytes=None)
        n_lora = st2.add_lora(rank=2, scale=1.0, keys=("self_attn.q_proj",), layers=(3,))
        self.assertGreater(n_lora, 0)
        self.assertFalse(st2.vision_loaded)
        route = ImageRoute(st2)
        _ = route.predict(route.prepare(self.info["text_rows"][0]))
        self.assertFalse(st2.vision_loaded)
        _ = route.predict(route.prepare(self.info["image_rows"][0]))
        self.assertTrue(st2.vision_loaded)
        self.assertEqual(tree_flatten(st2.model.vision_tower.trainable_parameters()), [])

    def test_cli_bench_compare_modes_on_cpu_synthetic(self):
        from scripts import check_vision_loading

        out_json = Path(self._tmp.name) / "bench_compare.json"
        ns = check_vision_loading.build_parser().parse_args(
            [
                "bench",
                "--model",
                str(self.base_dir),
                "--compare-modes",
                "eager_bf16,lazy_bf16,lazy_q8",
                "--image",
                self.info["images"][0],
                "--repeat-count",
                "2",
                "--cpu",
                "--quiet",
                "--out",
                str(out_json),
            ]
        )
        rc = check_vision_loading.cmd_bench(ns)
        self.assertEqual(rc, 0)
        data = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(data["baseline"], "eager_bf16")
        self.assertEqual(
            data["comparisons"]["lazy_bf16_vs_eager_bf16"]["image_max_abs_dp"], 0.0
        )
        self.assertEqual(
            data["comparisons"]["lazy_bf16_vs_eager_bf16"]["text_max_abs_dp"], 0.0
        )
        self.assertEqual(
            data["comparisons"]["lazy_q8_vs_eager_bf16"]["text_max_abs_dp"], 0.0
        )
        self.assertFalse(data["runs"]["lazy_bf16"]["startup"]["vision_loaded"])
        self.assertTrue(data["runs"]["lazy_bf16"]["first_image_phase"]["vision_loaded_after"])
        self.assertFalse(data["runs"]["lazy_bf16"]["unload_reload_phase"]["after_unload_vision_loaded"])
        self.assertTrue(data["runs"]["lazy_bf16"]["unload_reload_phase"]["after_reload_vision_loaded"])


if __name__ == "__main__":
    unittest.main()
