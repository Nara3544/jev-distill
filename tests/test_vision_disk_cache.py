"""A-4（凍結画像特徴のディスクキャッシュ）の CPU オフラインテスト。重みは読まない。"""
from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from types import SimpleNamespace

HAVE_MLX = importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("PIL") is not None


@unittest.skipUnless(HAVE_MLX, "mlx か Pillow が無い")
class VisionDiskCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        cls.mx = mx
        cls._device = mx.default_device()
        mx.set_default_device(mx.cpu)

    @classmethod
    def tearDownClass(cls):
        cls.mx.set_default_device(cls._device)

    def _make_tower(self, dtype=None, scale=1.0):
        import mlx.nn as nn

        mx = self.mx
        dtype = dtype or mx.float32

        class TinyPatchEmbed(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(4, 4, bias=False)
                self.proj.weight = mx.eye(4, dtype=dtype) * scale

        class TinyVisionTower(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = TinyPatchEmbed()
                self.calls = 0

            def __call__(self, pv, grid):
                self.calls += 1
                out = (pv @ self.patch_embed.proj.weight.T).astype(self.patch_embed.proj.weight.dtype)
                return out, None

        return TinyVisionTower()

    def _make_student(self, disk_dir=None, max_bytes=64 << 20, max_count=64, ram_count=8, ram_budget=64 << 20, dtype=None):
        from jevdistill.feature_cache import FeatureCache
        from jevdistill.h2o_student import H2OStudent

        mx = self.mx
        st = object.__new__(H2OStudent)
        vt = self._make_tower(dtype=dtype)
        st.model = SimpleNamespace(vision_tower=vt, training=False)
        st.processor = SimpleNamespace(image_processor=SimpleNamespace(to_dict=lambda: {"patch_size": 16, "v": 1}))
        st.min_pixels, st.max_pixels = 65536, 1638400
        st.model_dir = None
        st._vision_cache = FeatureCache(ram_count, ram_budget)
        st._vision_disk_cache = None
        st._vision_disk_enabled = False
        st._vision_fp_cache = None
        st._processor_fp_entry = None
        st.cache_labels, st._labels, st._label_weights = False, {}, None
        if disk_dir is not None:
            st.configure_disk_cache(disk_dir, max_bytes=max_bytes, max_count=max_count)
        return st, vt

    def _prep(self, value=1.0, grid=None, key=None):
        mx = self.mx
        return {
            "image_key": key,
            "pixel_values": mx.full((3, 4), value, dtype=mx.float32),
            "grid": mx.array(grid or [[1, 2, 2]], dtype=mx.int32),
        }

    def test_roundtrip_bfloat16_and_float32_and_lazy_dir(self):
        from jevdistill.vision_disk_cache import DiskFeatureCache

        mx = self.mx
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "disk-cache")
            c = DiskFeatureCache(sub, max_bytes=1 << 20, max_count=16)
            self.assertFalse(os.path.exists(sub))  # 最初の保存まで作らない
            for idx, dt in enumerate((mx.bfloat16, mx.float32)):
                arr = mx.array([[1.25, -2.5, 0.5, 3.0], [4.0, 0.0, -1.5, 2.25]], dtype=dt)
                key = f"{idx:064x}"
                self.assertTrue(c.put(key, arr, grid=[[1, 2, 2]]))
                self.assertTrue(os.path.exists(sub))
                loaded = c.get(key, expected_dtype=str(dt), expected_grid=[[1, 2, 2]])
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded.dtype, dt)
                self.assertTrue(mx.array_equal(arr, loaded).item())

    def test_invalidation_on_image_processor_weights_dtype_grid(self):
        from PIL import Image

        mx = self.mx
        with tempfile.TemporaryDirectory() as d:
            st, vt = self._make_student(disk_dir=d, ram_count=0, ram_budget=0)
            im1 = Image.new("RGB", (16, 16), (10, 20, 30))
            im2 = Image.new("RGB", (16, 16), (99, 20, 30))
            k1 = st._vision_source_key([im1])
            p1 = self._prep(1.0, key=k1)
            f1 = st._image_features(p1)
            self.assertEqual(vt.calls, 1)
            f1_hit = st._image_features(self._prep(1.0, key=k1))
            self.assertEqual(vt.calls, 1)
            self.assertTrue(mx.array_equal(f1, f1_hit).item())

            # 1) 画像が違う → 再計算
            k2 = st._vision_source_key([im2])
            st._image_features(self._prep(2.0, key=k2))
            self.assertEqual(vt.calls, 2)

            # 2) 前処理（processor）または max_pixels が違う → 再計算
            st.processor = SimpleNamespace(image_processor=SimpleNamespace(to_dict=lambda: {"patch_size": 16, "v": 2}))
            k1_proc = st._vision_source_key([im1])
            st._image_features(self._prep(1.0, key=k1_proc))
            self.assertEqual(vt.calls, 3)

            st.max_pixels = 800000
            k1_px = st._vision_source_key([im1])
            st._image_features(self._prep(1.0, key=k1_px))
            self.assertEqual(vt.calls, 4)

            # 3) 画像塔の重みが違う → 再計算
            vt.patch_embed.proj.weight = mx.eye(4, dtype=mx.float32) * 2.0
            f_w2 = st._image_features(self._prep(1.0, key=k1_px))
            self.assertEqual(vt.calls, 5)
            self.assertFalse(mx.array_equal(f1, f_w2).item())

            # 4) dtype が違う（float32 -> bfloat16）→ 再計算
            vt.patch_embed.proj.weight = mx.eye(4, dtype=mx.bfloat16) * 2.0
            f_bf = st._image_features(self._prep(1.0, key=k1_px))
            self.assertEqual(vt.calls, 6)
            self.assertEqual(f_bf.dtype, mx.bfloat16)

            # 5) grid が違う → 再計算
            st._image_features(self._prep(1.0, grid=[[1, 4, 2]], key=k1_px))
            self.assertEqual(vt.calls, 7)

    def test_corruption_and_metadata_mismatch_recovery(self):
        mx = self.mx
        with tempfile.TemporaryDirectory() as d:
            st, vt = self._make_student(disk_dir=d, ram_count=0, ram_budget=0)
            p = self._prep(3.0, key=b"img-corrupt")
            expected = st._image_features(p)
            self.assertEqual(vt.calls, 1)

            # 保存された safetensors ファイルを直接特定する
            files = [
                os.path.join(r, fn)
                for r, _ds, fs in os.walk(d)
                for fn in fs
                if fn.endswith(".safetensors")
            ]
            self.assertEqual(len(files), 1)
            fpath = files[0]

            # ケース A: ファイル破壊（壊れたヘッダ）
            with open(fpath, "wb") as f:
                f.write(b"NOT_A_SAFETENSORS_FILE")
            rec_a = st._image_features(self._prep(3.0, key=b"img-corrupt"))
            self.assertEqual(vt.calls, 2)
            self.assertEqual(st._vision_disk_cache.corrupt, 1)
            self.assertTrue(mx.array_equal(expected, rec_a).item())
            # 回復済みなので次はヒット
            st._image_features(self._prep(3.0, key=b"img-corrupt"))
            self.assertEqual(vt.calls, 2)

            # ケース B: テンソル中身改変（SHA-256 不一致）
            loaded, meta = mx.load(fpath, return_metadata=True)
            mx.save_safetensors(fpath, {"feats": loaded["feats"] + 1.0}, metadata=meta)
            rec_b = st._image_features(self._prep(3.0, key=b"img-corrupt"))
            self.assertEqual(vt.calls, 3)
            self.assertEqual(st._vision_disk_cache.corrupt, 2)
            self.assertTrue(mx.array_equal(expected, rec_b).item())

            # ケース C: dtype メタデータ不一致・feats キー欠落
            loaded, meta = mx.load(fpath, return_metadata=True)
            bad_meta = dict(meta, dtype="mlx.core.bfloat16")
            mx.save_safetensors(fpath, {"feats": loaded["feats"]}, metadata=bad_meta)
            st._image_features(self._prep(3.0, key=b"img-corrupt"))
            self.assertEqual(vt.calls, 4)
            self.assertEqual(st._vision_disk_cache.corrupt, 3)

            loaded, meta = mx.load(fpath, return_metadata=True)
            mx.save_safetensors(fpath, {"other": loaded["feats"]}, metadata=meta)
            st._image_features(self._prep(3.0, key=b"img-corrupt"))
            self.assertEqual(vt.calls, 5)
            self.assertEqual(st._vision_disk_cache.corrupt, 4)

    def test_capacity_limits_lru_and_oversize_and_disabled(self):
        from jevdistill.vision_disk_cache import DiskFeatureCache

        mx = self.mx
        with tempfile.TemporaryDirectory() as d:
            # 1) max_count=2 で LRU 追い出し（mtime 順）
            c = DiskFeatureCache(os.path.join(d, "count"), max_bytes=10 << 20, max_count=2)
            a = mx.ones((2, 4), dtype=mx.float32)
            k1, k2, k3 = f"{1:064x}", f"{2:064x}", f"{3:064x}"
            c.put(k1, a, grid=[[1, 2, 2]])
            c.put(k2, a * 2, grid=[[1, 2, 2]])
            os.utime(c.entry_path(k1), ns=(1000, 1000))
            os.utime(c.entry_path(k2), ns=(2000, 2000))
            # k1 を触って新しくし、k2 が追い出されることを確かめる
            self.assertIsNotNone(c.get(k1, "mlx.core.float32", [[1, 2, 2]]))
            os.utime(c.entry_path(k1), ns=(3000, 3000))
            c.put(k3, a * 3, grid=[[1, 2, 2]])
            self.assertEqual(c.evictions, 1)
            self.assertEqual(c.stats()["count"], 2)
            self.assertIsNotNone(c.get(k1, "mlx.core.float32", [[1, 2, 2]]))
            self.assertIsNone(c.get(k2, "mlx.core.float32", [[1, 2, 2]]))

            # 2) max_bytes 上限 & oversize（巨大エントリで既存を消さない）
            c_bytes = DiskFeatureCache(os.path.join(d, "bytes"), max_bytes=600, max_count=10)
            small = mx.ones((1, 4), dtype=mx.float32)
            c_bytes.put(k1, small, grid=[[1, 2, 2]])
            huge = mx.ones((200, 4), dtype=mx.float32)  # 3200 bytes > 600
            self.assertFalse(c_bytes.put(k2, huge, grid=[[1, 2, 2]]))
            self.assertEqual(c_bytes.oversize, 1)
            self.assertIsNotNone(c_bytes.get(k1, "mlx.core.float32", [[1, 2, 2]]))

            # 3) 無効設定（空文字や上限 0）はディスクに触れない
            c_off = DiskFeatureCache("", max_bytes=1024, max_count=10)
            self.assertFalse(c_off.enabled)
            self.assertFalse(c_off.put(k1, small))
            c_zero = DiskFeatureCache(os.path.join(d, "never"), max_bytes=0, max_count=10)
            self.assertFalse(c_zero.enabled)
            self.assertFalse(c_zero.put(k1, small))
            self.assertFalse(os.path.exists(os.path.join(d, "never")))

    def test_atomic_write_cleanup_on_failure(self):
        from jevdistill.vision_disk_cache import DiskFeatureCache

        mx = self.mx
        with tempfile.TemporaryDirectory() as d:
            c = DiskFeatureCache(d, max_bytes=1 << 20, max_count=10)
            k = f"{9:064x}"
            good = mx.ones((2, 4), dtype=mx.float32)
            self.assertTrue(c.put(k, good, grid=[[1, 2, 2]]))

            orig_save = mx.save_safetensors

            def failing_save(path, arrays, metadata=None):
                with open(path, "wb") as f:
                    f.write(b"partial")
                raise RuntimeError("simulated write failure")

            mx.save_safetensors = failing_save
            try:
                with self.assertRaises(RuntimeError):
                    c.put(k, good * 5, grid=[[1, 2, 2]])
            finally:
                mx.save_safetensors = orig_save

            # tmp ファイルが残らず、元の有効ファイルも壊れていない
            leftovers = [fn for _r, _ds, fs in os.walk(d) for fn in fs if ".tmp." in fn]
            self.assertEqual(leftovers, [])
            loaded = c.get(k, "mlx.core.float32", [[1, 2, 2]])
            self.assertIsNotNone(loaded)
            self.assertTrue(mx.array_equal(good, loaded).item())

    def test_dev_scope_reuse_without_train_pollution(self):
        mx = self.mx
        with tempfile.TemporaryDirectory() as d:
            st, vt = self._make_student(disk_dir=d, ram_count=2, ram_budget=64 << 20)
            # dev 評価 1 回目（ディスク有効）
            st.set_disk_cache_enabled(True)
            dev_p = self._prep(1.5, key=b"dev-img")
            f_dev1 = st._image_features(dev_p)
            self.assertEqual((vt.calls, st._vision_disk_cache.writes), (1, 1))

            # 学習中（scope=dev なのでディスク無効）
            st.set_disk_cache_enabled(False)
            st._image_features(self._prep(2.5, key=b"train-img-1"))
            st._image_features(self._prep(3.5, key=b"train-img-2"))
            self.assertEqual((vt.calls, st._vision_disk_cache.writes), (3, 1))

            # RAM キャッシュをクリアしてから dev 評価 2 回目（ディスクからヒット）
            st.configure_cache(2, 64 << 20)
            st.set_disk_cache_enabled(True)
            f_dev2 = st._image_features(self._prep(1.5, key=b"dev-img"))
            self.assertEqual((vt.calls, st._vision_disk_cache.hits, st._vision_disk_cache.writes), (3, 1, 1))
            self.assertTrue(mx.array_equal(f_dev1, f_dev2).item())

    def test_unrelated_model_ckpt_and_symlinks_untouched_by_get_put_evict(self):
        from jevdistill.vision_disk_cache import DiskFeatureCache, _NAMESPACE_DIR

        mx = self.mx
        with tempfile.TemporaryDirectory() as d:
            cache_dir = os.path.join(d, "model_or_run")
            ext_dir = os.path.join(d, "external")
            os.makedirs(os.path.join(cache_dir, "ckpt"), exist_ok=True)
            os.makedirs(os.path.join(cache_dir, "best"), exist_ok=True)
            os.makedirs(ext_dir, exist_ok=True)

            protected = [
                os.path.join(cache_dir, "model.safetensors"),
                os.path.join(cache_dir, "ckpt", "adapters.safetensors"),
                os.path.join(cache_dir, "ckpt", "optimizer.safetensors"),
                os.path.join(cache_dir, "best", "adapters.safetensors"),
                os.path.join(ext_dir, "secret.safetensors"),
            ]
            for i, p in enumerate(protected):
                mx.save_safetensors(p, {"w": mx.full((2, 2), float(i + 1), dtype=mx.float32)})
            snapshots = {}
            for p in protected:
                with open(p, "rb") as f:
                    snapshots[p] = f.read()

            link_file = os.path.join(cache_dir, "link_weights.safetensors")
            link_dir = os.path.join(cache_dir, "00")
            os.symlink(os.path.join(ext_dir, "secret.safetensors"), link_file)
            os.symlink(ext_dir, link_dir)

            c = DiskFeatureCache(cache_dir, max_bytes=10 << 20, max_count=2)
            arr = mx.ones((2, 4), dtype=mx.float32)
            k1, k2, k3 = f"{0:064x}", f"{1:064x}", f"{2:064x}"
            self.assertTrue(c.put(k1, arr, grid=[[1, 2, 2]]))
            self.assertTrue(c.put(k2, arr * 2, grid=[[1, 2, 2]]))
            os.utime(c.entry_path(k1), ns=(1000, 1000))
            os.utime(c.entry_path(k2), ns=(2000, 2000))
            self.assertTrue(c.put(k3, arr * 3, grid=[[1, 2, 2]]))

            self.assertGreaterEqual(c.evictions, 1)
            self.assertEqual(c.stats()["count"], 2)
            self.assertIsNone(c.get(k1, "mlx.core.float32", [[1, 2, 2]]))
            self.assertIsNotNone(c.get(k2, "mlx.core.float32", [[1, 2, 2]]))
            self.assertIsNotNone(c.get(k3, "mlx.core.float32", [[1, 2, 2]]))
            self.assertIn(_NAMESPACE_DIR, c.entry_path(k3))

            for p, raw in snapshots.items():
                self.assertTrue(os.path.exists(p), p)
                with open(p, "rb") as f:
                    self.assertEqual(f.read(), raw, p)
            self.assertTrue(os.path.islink(link_file))
            self.assertTrue(os.path.islink(link_dir))

    def test_symlink_defenses_at_every_level_and_foreign_file_in_namespace(self):
        from jevdistill.vision_disk_cache import DiskFeatureCache, _NAMESPACE_DIR

        mx = self.mx
        arr = mx.ones((2, 4), dtype=mx.float32)
        with tempfile.TemporaryDirectory() as d:
            # 1) cache_dir 自体がシンボリックリンク
            target_root = os.path.join(d, "target_root")
            os.makedirs(target_root, exist_ok=True)
            link_root = os.path.join(d, "link_root")
            os.symlink(target_root, link_root)
            c_root_link = DiskFeatureCache(link_root, max_bytes=1 << 20, max_count=8)
            k0 = f"{10:064x}"
            self.assertFalse(c_root_link.put(k0, arr, grid=[[1, 2, 2]]))
            self.assertIsNone(c_root_link.get(k0, "mlx.core.float32", [[1, 2, 2]]))
            self.assertEqual(os.listdir(target_root), [])

            # 2) 専用名前空間ディレクトリがシンボリックリンク
            base2 = os.path.join(d, "base2")
            ext2 = os.path.join(d, "ext2")
            os.makedirs(base2, exist_ok=True)
            os.makedirs(ext2, exist_ok=True)
            os.symlink(ext2, os.path.join(base2, _NAMESPACE_DIR))
            c_ns_link = DiskFeatureCache(base2, max_bytes=1 << 20, max_count=8)
            self.assertFalse(c_ns_link.put(k0, arr, grid=[[1, 2, 2]]))
            self.assertIsNone(c_ns_link.get(k0, "mlx.core.float32", [[1, 2, 2]]))
            self.assertEqual(os.listdir(ext2), [])

            # 3) 名前空間内のシャードディレクトリ・エントリファイルがシンボリックリンク、または無関係な safetensors
            base3 = os.path.join(d, "base3")
            ext3 = os.path.join(d, "ext3")
            os.makedirs(ext3, exist_ok=True)
            ext_secret = os.path.join(ext3, "secret.safetensors")
            mx.save_safetensors(ext_secret, {"feats": arr * 9})
            with open(ext_secret, "rb") as f:
                ext_secret_bytes = f.read()

            c = DiskFeatureCache(base3, max_bytes=1 << 20, max_count=2)
            k_valid = "aa" + "0" * 62
            k_valid2 = "bb" + "0" * 62
            self.assertTrue(c.put(k_valid, arr, grid=[[1, 2, 2]]))

            # 3a) シャード "00" を外部ディレクトリへのシンボリックリンクにする
            k_shard_link = "00" + "1" * 62
            os.symlink(ext3, os.path.join(base3, _NAMESPACE_DIR, "00"))
            self.assertFalse(c.put(k_shard_link, arr, grid=[[1, 2, 2]]))
            self.assertIsNone(c.get(k_shard_link, "mlx.core.float32", [[1, 2, 2]]))
            self.assertEqual(os.listdir(ext3), ["secret.safetensors"])

            # 3b) エントリファイル位置にシンボリックリンクを置く
            k_entry_link = "01" + "2" * 62
            os.makedirs(os.path.join(base3, _NAMESPACE_DIR, "01"), exist_ok=True)
            entry_link_path = c.entry_path(k_entry_link)
            os.symlink(ext_secret, entry_link_path)
            self.assertIsNone(c.get(k_entry_link, "mlx.core.float32", [[1, 2, 2]]))
            self.assertFalse(c.put(k_entry_link, arr * 4, grid=[[1, 2, 2]]))
            self.assertTrue(os.path.islink(entry_link_path))

            # 3c) 名前空間内の正規ファイル位置に無関係な（format="vision-disk-v1" でない）safetensors を置く
            k_foreign = "02" + "3" * 62
            os.makedirs(os.path.join(base3, _NAMESPACE_DIR, "02"), exist_ok=True)
            foreign_path = c.entry_path(k_foreign)
            mx.save_safetensors(foreign_path, {"weight": arr * 7})
            with open(foreign_path, "rb") as f:
                foreign_bytes = f.read()
            self.assertIsNone(c.get(k_foreign, "mlx.core.float32", [[1, 2, 2]]))
            self.assertFalse(c.put(k_foreign, arr * 5, grid=[[1, 2, 2]]))

            # eviction を起こしてもシンボリックリンクも無関係 safetensors も外部ファイルも消えない・変わらない
            self.assertTrue(c.put(k_valid2, arr * 2, grid=[[1, 2, 2]]))
            self.assertTrue(c.put("cc" + "0" * 62, arr * 3, grid=[[1, 2, 2]]))
            with open(ext_secret, "rb") as f:
                self.assertEqual(f.read(), ext_secret_bytes)
            with open(foreign_path, "rb") as f:
                self.assertEqual(f.read(), foreign_bytes)
            self.assertTrue(os.path.islink(entry_link_path))

            # 4) 不正キーはすべて拒否され、何もしない
            for bad_key in ("model", "adapters", "../evil", "0" * 63, "G" * 64):
                with self.assertRaises(ValueError):
                    c.entry_path(bad_key)
                self.assertIsNone(c.get(bad_key, "mlx.core.float32", [[1, 2, 2]]))
                self.assertFalse(c.put(bad_key, arr, grid=[[1, 2, 2]]))


if __name__ == "__main__":
    unittest.main()
