"""jevdistill.lora_fusion と scripts.check_lora_fusion のオフライン CPU テスト。

実モデルの重み・GPU・通信・学習は一切使わない。
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from jevdistill import expert_router as er
from jevdistill import lora_fusion as lf
from jevdistill import ui32

ROOT = Path(__file__).resolve().parents[1]
HAS_MLX = importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("mlx_vlm") is not None


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("check_lora_fusion_cli", ROOT / "scripts" / "check_lora_fusion.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_fake_base(tmp: Path, *, num_layers: int = 2, rev: str = "rev-fusion-test") -> Path:
    d = tmp / "base-model"
    d.mkdir()
    (d / ".h2o_revision").write_text(rev + "\n", encoding="utf-8")
    (d / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": num_layers}}), encoding="utf-8")
    return d


def _make_toy_student(
    base_dir: Path,
    *,
    num_layers: int = 2,
    quantized: bool = True,
    bias: bool = False,
    seed: int = 0,
):
    import mlx.core as mx
    import mlx.nn as nn

    mx.set_default_device(mx.cpu)
    mx.random.seed(seed)

    def make_lin():
        if quantized:
            return nn.QuantizedLinear(64, 64, bias=bias, group_size=64, bits=8, mode="affine")
        return nn.Linear(64, 64, bias=bias)

    blocks = [NS(mlp=NS(down_proj=make_lin(), up_proj=make_lin())) for _ in range(num_layers)]
    head = nn.Linear(64, 2, bias=False)
    arrs = [head.weight]
    for b in blocks:
        for proj in (b.mlp.down_proj, b.mlp.up_proj):
            arrs.append(proj.weight)
            if quantized:
                arrs.extend((proj.scales, proj.biases))
            if bias:
                arrs.append(proj.bias)
    mx.eval(arrs)

    class ToyStudent:
        def __init__(self):
            self.model_dir = str(base_dir)
            self.model = NS(training=False)
            self.lm = NS(model=NS(layers=blocks))
            self.lora_config = None
            self._labels = {"cached": mx.array([1.0])}

        def prepare(self, row):
            return dict(row)

        def predict(self, prep, use_vision_cache=False):
            h = prep["x"]
            for blk in self.lm.model.layers:
                h = blk.mlp.down_proj(h)
                h = blk.mlp.up_proj(h)
            logits = head(h)[0].astype(mx.float32)
            probs = mx.softmax(logits)
            mx.eval(probs)
            return [float(v) for v in probs.tolist()]

    return ToyStudent()


def _make_adapter_dir(
    tmp: Path,
    base_dir: Path,
    *,
    name: str = "adapter",
    layers: tuple[int, ...] = (0, 1),
    keys: tuple[str, ...] = ("mlp.down_proj",),
    rank: int = 4,
    scale: float = 2.0,
    in_dim: int = 64,
    out_dim: int = 64,
    val: float | None = None,
    revision: str = "rev-fusion-test",
    base_model_dir: str | None = None,
    extra_tensor: bool = False,
    drop_lora_b: bool = False,
    n_modules: int | None = None,
    nonfinite: bool = False,
) -> Path:
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    d = tmp / name
    d.mkdir()
    tensors = {}
    for i in layers:
        for k in keys:
            pfx = f"language_model.model.layers.{i}.{k}."
            if val is not None:
                a = mx.full((in_dim, rank), val, dtype=mx.bfloat16)
                b = mx.full((rank, out_dim), val, dtype=mx.bfloat16)
            else:
                a = mx.random.normal((in_dim, rank), dtype=mx.bfloat16) * 0.25
                b = mx.random.normal((rank, out_dim), dtype=mx.bfloat16) * 0.25
            tensors[pfx + "lora_a"] = a
            if not drop_lora_b:
                tensors[pfx + "lora_b"] = b
    if nonfinite:
        first_k = next(iter(tensors))
        tensors[first_k] = mx.full(tensors[first_k].shape, float("nan"), dtype=mx.bfloat16)
    if extra_tensor:
        tensors["language_model.model.embed_tokens.weight"] = mx.ones((2, 2), dtype=mx.bfloat16)
    mx.save_safetensors(str(d / er.ADAPTER_FILE), tensors)
    rel = base_model_dir if base_model_dir is not None else os.path.normpath(os.path.relpath(str(base_dir), ROOT))
    cfg = {
        "base_model_dir": rel,
        "base_revision": revision,
        "lora": {
            "rank": rank,
            "scale": scale,
            "dropout": 0.0,
            "keys": list(keys),
            "layers": list(layers),
            "n_modules": n_modules if n_modules is not None else len(layers) * len(keys),
        },
    }
    (d / er.CONFIG_FILE).write_text(json.dumps(cfg), encoding="utf-8")
    return d


class ConfigAndPureUnitTests(unittest.TestCase):
    def test_config_defaults_and_validation(self):
        cfg = lf.LoraFusionConfig()
        self.assertFalse(cfg.enabled)
        self.assertFalse(cfg.dequantize)
        self.assertEqual(cfg.memory_mode, "resident")
        with self.assertRaises(ValueError):
            lf.LoraFusionConfig(enabled="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lf.LoraFusionConfig(memory_mode="unknown")
        with self.assertRaises(ValueError):
            lf.LoraFusionConfig(clear_cache_every=-1)
        with self.assertRaises(ValueError):
            lf.LoraFusionConfig(cache_limit_bytes=0)
        with self.assertRaises(ValueError):
            lf.LoraFusionConfig(cache_limit_bytes=True)  # type: ignore[arg-type]

    def test_compare_arms_logic(self):
        cli = _load_cli_module()

        def make_arm(img_probs, txt_probs, ui_probs, lat_p50=100.0, lat_p95=120.0, peak_gb=6.0):
            screens_rows = [
                {
                    "id": f"s-{i}",
                    "pair_id": f"p-{i // 2}",
                    "has_image": True,
                    "tags": [],
                    "gold": [1.0, 0.0] if i % 2 == 0 else [0.0, 1.0],
                    "p": p,
                    "prompt": f"ps-{i}",
                }
                for i, p in enumerate(img_probs)
            ]
            txt_rows = [
                {
                    "id": f"t-{i}",
                    "has_image": False,
                    "tags": [],
                    "gold": [1.0, 0.0],
                    "p": p,
                    "prompt": f"pt-{i}",
                }
                for i, p in enumerate(txt_probs)
            ]
            # Minimal valid ui32 rows using real ui32 design
            design_rows = ui32.make_rows(ui32.design(), lambda sc: f"img/{sc['screen']}.png")
            ui_rows = []
            for r, p in zip(design_rows, ui_probs):
                ui_rows.append(
                    {
                        "id": r["id"],
                        "has_image": True,
                        "gold": r["gold"],
                        "p": p,
                        "prompt": f"pu-{r['id']}",
                        "ui32": r["ui32"],
                    }
                )
            return {
                "sets": {
                    "screens": {
                        "summary": {
                            "image_heldout_font": {"n": 0},
                            "image": {"acc": 1.0, "pair_acc": 1.0, "ece": 0.05, "nll": 0.05},
                        },
                        "rows": screens_rows,
                    },
                    "ja": {"summary": {"acc": 1.0, "ece": 0.05, "nll": 0.05}, "rows": txt_rows},
                    "ui32": {"summary": {}, "rows": ui_rows},
                },
                "latency_all": {"image": {"n": 4, "p50": lat_p50, "p95": lat_p95}},
                "memory": {"phys_footprint_peak_gb": peak_gb},
            }

        ui_gold_probs = [[0.9, 0.1] if r["gold"][0] == 1.0 else [0.1, 0.9] for r in ui32.make_rows(ui32.design(), lambda sc: "x.png")]
        u = make_arm([[0.9, 0.1], [0.1, 0.9]], [[0.8, 0.2]], ui_gold_probs, lat_p95=120.0)
        # 8bit 再量子化で画像確率は微小に動くが、文字は完全一致・退行ゼロ・高速化 -> pass
        f_ok = make_arm([[0.89, 0.11], [0.11, 0.89]], [[0.8, 0.2]], ui_gold_probs, lat_p95=90.0)
        comp = cli.compare_arms(u, f_ok, base_arm=u)
        self.assertEqual(comp["status"], "pass")
        self.assertTrue(comp["text_identical_vs_unfused"])
        self.assertTrue(comp["text_identical_vs_base"])
        self.assertGreater(comp["prob_diff_by_set"]["screens"]["max_abs_dp"], 0.0)

        # 文字が 1e-5 でも変わったら reject
        f_txt_bad = make_arm([[0.89, 0.11], [0.11, 0.89]], [[0.80001, 0.19999]], ui_gold_probs, lat_p95=90.0)
        comp_txt = cli.compare_arms(u, f_txt_bad)
        self.assertEqual(comp_txt["status"], "reject")
        self.assertFalse(comp_txt["text_identical_vs_unfused"])

        # 画像の行・ペア退行があれば reject
        f_reg = make_arm([[0.4, 0.6], [0.1, 0.9]], [[0.8, 0.2]], ui_gold_probs, lat_p95=90.0)
        comp_reg = cli.compare_arms(u, f_reg)
        self.assertEqual(comp_reg["status"], "reject")
        self.assertEqual(comp_reg["row_regressions"], [["screens", "s-0"]])
        self.assertEqual(comp_reg["pair_regressions"], ["p-0"])

        # ui32 退行があれば reject
        ui_flipped = list(ui_gold_probs)
        ui_flipped[0] = [1.0 - ui_flipped[0][0], 1.0 - ui_flipped[0][1]]
        f_ui_bad = make_arm([[0.89, 0.11], [0.11, 0.89]], [[0.8, 0.2]], ui_flipped, lat_p95=90.0)
        comp_ui = cli.compare_arms(u, f_ui_bad)
        self.assertEqual(comp_ui["status"], "reject")
        self.assertTrue(comp_ui["ui_changes"]["regressions"])


@unittest.skipUnless(HAS_MLX, "MLX / mlx_vlm が無い")
class MLXLoraFusionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="jev_test_lf_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.base_dir = _make_fake_base(self.tmp)
        self.student = _make_toy_student(self.base_dir)
        self.adapter_dir = _make_adapter_dir(self.tmp, self.base_dir)

    def test_explicit_opt_in_and_inference_only(self):
        import mlx.core as mx

        # import しただけでは H2OStudent もモデルも変わらない
        self.assertIsNone(self.student.lora_config)
        # enabled=True なしでは FusedImageRoute は拒否
        with self.assertRaises(lf.LoraFusionOptInError):
            lf.FusedImageRoute(self.student, str(self.adapter_dir))
        with self.assertRaises(lf.LoraFusionOptInError):
            lf.FusedImageRoute(self.student, str(self.adapter_dir), config=lf.LoraFusionConfig(enabled=False))

        # build_image_route / lora_fusion_context の既定は未融合
        with lf.build_image_route(self.student, str(self.adapter_dir)) as r_default:
            self.assertFalse(r_default.is_fused)
            self.assertIsInstance(r_default, lf.UnfusedImageRoute)
        with lf.lora_fusion_context(self.student, str(self.adapter_dir)) as r_ctx:
            self.assertFalse(r_ctx.is_fused)

        # training=True は拒否
        self.student.model.training = True
        with self.assertRaises(lf.LoraFusionError):
            lf.FusedImageRoute(self.student, str(self.adapter_dir), enabled=True)
        self.student.model.training = False

        # 推論途中に training=True へ切り替えた場合は base に復元してから拒否
        with lf.FusedImageRoute(self.student, str(self.adapter_dir), enabled=True) as route:
            x = mx.random.normal((1, 64), dtype=mx.bfloat16)
            route.predict({"x": x, "pixel_values": mx.ones((1,))})
            self.assertFalse(route.is_base())
            self.student.model.training = True
            with self.assertRaises(lf.LoraFusionError):
                route.predict({"x": x, "pixel_values": mx.ones((1,))})
            self.assertTrue(route.is_base())
            self.student.model.training = False

    def test_base_and_adapter_verification_rejections(self):
        # 1) .h2o_revision 欠損
        bad_base = self.tmp / "no-rev"
        bad_base.mkdir()
        self.student.model_dir = str(bad_base)
        with self.assertRaises(lf.AdapterVerificationError):
            lf.FusedImageRoute(self.student, str(self.adapter_dir), enabled=True)
        self.student.model_dir = str(self.base_dir)

        # 2) 各種不正アダプタ
        bad_cases = [
            dict(name="bad_rev", revision="wrong-rev"),
            dict(name="bad_dir", base_model_dir="models/other"),
            dict(name="bad_layer", layers=(0, 9)),
            dict(name="bad_key", keys=("lm_head",)),
            dict(name="extra_tensor", extra_tensor=True),
            dict(name="missing_b", drop_lora_b=True),
            dict(name="bad_nmod", n_modules=99),
            dict(name="bad_shape", in_dim=32),
            dict(name="nan_lora", nonfinite=True),
        ]
        for kw in bad_cases:
            bad_ad = _make_adapter_dir(self.tmp, self.base_dir, **kw)
            with self.subTest(case=kw["name"]):
                with self.assertRaises(lf.AdapterVerificationError):
                    lf.FusedImageRoute(self.student, str(bad_ad), enabled=True)
                # 失敗後も素のモデルは完全に base のまま
                self.assertIsNone(self.student.lora_config)

        # 3) シンボリックリンク拒否
        sym_dir = self.tmp / "sym_adapter"
        sym_dir.mkdir()
        os.symlink(self.adapter_dir / er.ADAPTER_FILE, sym_dir / er.ADAPTER_FILE)
        (sym_dir / er.CONFIG_FILE).write_bytes((self.adapter_dir / er.CONFIG_FILE).read_bytes())
        with self.assertRaises(lf.AdapterVerificationError):
            lf.FusedImageRoute(self.student, str(sym_dir), enabled=True)

        # 4) 既に LoRA 適用済みの student へ adapter_dir 重複指定は拒否
        self.student.lora_config = {"rank": 4, "layers": [0, 1], "keys": ["mlp.down_proj"], "n_modules": 2}
        with self.assertRaises(lf.AdapterVerificationError):
            lf.FusedImageRoute(self.student, str(self.adapter_dir), enabled=True)

    def test_fusion_matches_loralinear_fuse_and_preserves_originals(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.trainer.peft import LoRALinear

        mx.random.seed(42)
        # 原本のオブジェクト参照とテンソル値とディスク sha256 を記録
        orig_slots = [(b.mlp.down_proj, bytes(memoryview(b.mlp.down_proj.weight))) for b in self.student.lm.model.layers]
        disk_before = {
            p: _sha256(p)
            for p in [
                self.base_dir / ".h2o_revision",
                self.base_dir / "config.json",
                self.adapter_dir / er.ADAPTER_FILE,
                self.adapter_dir / er.CONFIG_FILE,
            ]
        }

        x_img = mx.random.normal((1, 64), dtype=mx.bfloat16)
        x_txt = mx.random.normal((1, 64), dtype=mx.bfloat16)
        mx.eval(x_img, x_txt)
        base_txt_ref = self.student.predict({"x": x_txt, "pixel_values": None})
        base_img_ref = self.student.predict({"x": x_img, "pixel_values": mx.ones((1,))})

        # Unfused 出力と、手動 LoRALinear.fuse(dequantize=False) 出力を取得
        with lf.build_image_route(self.student, str(self.adapter_dir), fuse=False) as r_unfused:
            unfused_img = r_unfused.predict({"x": x_img, "pixel_values": mx.ones((1,))})
            unfused_txt = r_unfused.predict({"x": x_txt, "pixel_values": None})
            self.assertEqual(unfused_txt, base_txt_ref)

        # resident / disk の両モードで、テキスト完全一致・画像が LoRALinear.fuse と一致・再量子化差があることを確認
        for mode in ("resident", "disk"):
            with self.subTest(memory_mode=mode):
                with lf.FusedImageRoute(
                    self.student,
                    str(self.adapter_dir),
                    enabled=True,
                    memory_mode=mode,
                    clear_cache_every=1,
                    cache_limit_bytes=64 << 20,
                ) as route:
                    self.assertTrue(route.is_base())
                    self.assertEqual(route.metadata["n_modules"], 2)
                    self.assertEqual(route.metadata["n_quantized_modules"], 2)
                    self.assertGreater(route.metadata["released_lora_bytes"], 0)
                    # 文字 -> 画像 -> 画像 -> 文字 -> 文字 -> 画像 の交互切替
                    for is_img in (False, True, True, False, False, True):
                        prep = {"x": x_img if is_img else x_txt, "pixel_values": mx.ones((1,)) if is_img else None}
                        out = route.predict(prep)
                        if is_img:
                            self.assertFalse(route.is_base())
                            # 8bit QuantizedLinear のまま融合されていること
                            for blk in self.student.lm.model.layers:
                                self.assertIsInstance(blk.mlp.down_proj, nn.QuantizedLinear)
                                self.assertEqual(blk.mlp.down_proj.bits, 8)
                            # ベースとも未融合とも異なる（8bit 再量子化差を前提）
                            self.assertNotEqual(out, base_img_ref)
                            diff_unfused = max(abs(a - b) for a, b in zip(out, unfused_img))
                            self.assertGreater(diff_unfused, 0.0)
                        else:
                            self.assertTrue(route.is_base())
                            self.assertEqual(out, base_txt_ref)
                            if mode == "disk":
                                # disk モードは文字要求時に融合モジュール参照を手放す
                                self.assertTrue(all(s.fused_linear is None for s in route._slots))
                # close 後に完全復元
                self.assertTrue(all(blk.mlp.down_proj is orig for blk, (orig, _) in zip(self.student.lm.model.layers, orig_slots)))

        # Path B (事前に LoRALinear を組み込んだ student) でも動作し、LoRALinear.fuse とビット一致
        weights = mx.load(str(self.adapter_dir / er.ADAPTER_FILE))
        for i, blk in enumerate(self.student.lm.model.layers):
            ll = LoRALinear.from_base(blk.mlp.down_proj, r=4, dropout=0.0, scale=2.0)
            ll.lora_a = weights[f"language_model.model.layers.{i}.mlp.down_proj.lora_a"]
            ll.lora_b = weights[f"language_model.model.layers.{i}.mlp.down_proj.lora_b"]
            blk.mlp.down_proj = ll
        self.student.lora_config = {"rank": 4, "scale": 2.0, "dropout": 0.0, "keys": ["mlp.down_proj"], "layers": [0, 1], "n_modules": 2}
        manual_fused = [blk.mlp.down_proj.fuse(dequantize=False) for blk in self.student.lm.model.layers]
        mx.eval([p for m in manual_fused for p in (m.weight, m.scales, m.biases)])

        with lf.FusedImageRoute(self.student, enabled=True) as route_b:
            self.assertIsNone(self.student.lora_config)
            img_b = route_b.predict({"x": x_img, "pixel_values": mx.ones((1,))})
            for idx, blk in enumerate(self.student.lm.model.layers):
                self.assertEqual(bytes(memoryview(blk.mlp.down_proj.weight)), bytes(memoryview(manual_fused[idx].weight)))
                self.assertEqual(bytes(memoryview(blk.mlp.down_proj.scales)), bytes(memoryview(manual_fused[idx].scales)))
                self.assertEqual(bytes(memoryview(blk.mlp.down_proj.biases)), bytes(memoryview(manual_fused[idx].biases)))
            txt_b = route_b.predict({"x": x_txt, "pixel_values": None})
            self.assertEqual(txt_b, base_txt_ref)
            self.assertNotEqual(img_b, unfused_img)

        # 原本オブジェクト・配列・ディスクファイルが一切改変されていないこと
        for blk, (orig, raw_w) in zip(self.student.lm.model.layers, orig_slots):
            self.assertIs(blk.mlp.down_proj, orig)
            self.assertEqual(bytes(memoryview(orig.weight)), raw_w)
        for p, h in disk_before.items():
            self.assertEqual(_sha256(p), h)

    def test_bias_and_unquantized_linear_and_restore_after_predict(self):
        import mlx.core as mx

        st_lin = _make_toy_student(self.base_dir, quantized=False, bias=True, seed=1)
        x = mx.random.normal((1, 64), dtype=mx.bfloat16)
        mx.eval(x)
        base_out = st_lin.predict({"x": x, "pixel_values": None})
        with lf.FusedImageRoute(
            st_lin,
            str(self.adapter_dir),
            enabled=True,
            restore_after_predict=True,
        ) as route:
            img_out = route.predict({"x": x, "pixel_values": mx.ones((1,))})
            self.assertTrue(route.is_base())
            self.assertNotEqual(img_out, base_out)
            self.assertEqual(route.predict({"x": x, "pixel_values": None}), base_out)

    def test_exception_restoration_and_broken_state(self):
        import mlx.core as mx

        x = mx.random.normal((1, 64), dtype=mx.bfloat16)
        mx.eval(x)

        # 1) 融合途中の失敗でも元のスロットが維持され、キャッシュ上限や一時 dir も漏れない
        orig_limit = mx.set_cache_limit(128 << 20)
        mx.set_cache_limit(orig_limit)
        orig_fuse = lf._fuse_linear_weights
        fuse_calls = {"n": 0}

        def flaky_fuse(*fargs, **fkwargs):
            fuse_calls["n"] += 1
            if fuse_calls["n"] == 2:
                raise RuntimeError("mid-fuse boom")
            return orig_fuse(*fargs, **fkwargs)

        with patch.object(lf, "_fuse_linear_weights", side_effect=flaky_fuse):
            with self.assertRaisesRegex(RuntimeError, "mid-fuse boom"):
                lf.FusedImageRoute(
                    self.student,
                    str(self.adapter_dir),
                    enabled=True,
                    memory_mode="disk",
                    cache_limit_bytes=32 << 20,
                )
        self.assertEqual(mx.set_cache_limit(orig_limit), orig_limit)

        # 2) predict 中の例外で即 base へ復元
        orig_predict = self.student.predict
        with lf.FusedImageRoute(self.student, str(self.adapter_dir), enabled=True) as route:
            def boom_predict(prep, use_vision_cache=False):
                raise RuntimeError("forward boom")

            self.student.predict = boom_predict
            with self.assertRaisesRegex(RuntimeError, "forward boom"):
                route.predict({"x": x, "pixel_values": mx.ones((1,))})
            self.assertTrue(route.is_base())
            self.assertGreaterEqual(route.stats["exception_restores"], 1)
            self.student.predict = orig_predict
            # 復元後は正常に再推論できる
            route.predict({"x": x, "pixel_values": mx.ones((1,))})

        # 3) switch 途中の例外でもロールバックされる
        with lf.FusedImageRoute(self.student, str(self.adapter_dir), enabled=True) as route:
            real_set = lf._set
            calls = {"n": 0}

            def flaky_set(obj, key, val):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("switch boom")
                return real_set(obj, key, val)

            with patch.object(lf, "_set", side_effect=flaky_set):
                with self.assertRaisesRegex(RuntimeError, "switch boom"):
                    route.predict({"x": x, "pixel_values": mx.ones((1,))})
            self.assertTrue(route.is_base())

        # 4) ロールバック自体も失敗したら LoraFusionBrokenError で以後の推論を停止
        with lf.FusedImageRoute(self.student, str(self.adapter_dir), enabled=True) as route:
            def always_fail_set(obj, key, val):
                raise RuntimeError("broken set")

            with patch.object(lf, "_set", side_effect=always_fail_set):
                with self.assertRaises(lf.LoraFusionBrokenError):
                    route.predict({"x": x, "pixel_values": mx.ones((1,))})
            with self.assertRaises(lf.LoraFusionBrokenError):
                route.predict({"x": x, "pixel_values": None})

        # 5) with ブロック内の例外でも close() で復元される
        with self.assertRaises(ValueError):
            with lf.FusedImageRoute(self.student, str(self.adapter_dir), enabled=True) as route:
                route.predict({"x": x, "pixel_values": mx.ones((1,))})
                self.assertFalse(route.is_base())
                raise ValueError("caller boom")
        # close 後、slot は元に戻っている
        self.assertTrue(route.is_base())

    def test_cli_cpu_mock_and_training_guard(self):
        cli = _load_cli_module()
        for mem_mode in ("resident", "disk"):
            out_json = self.tmp / f"cpu_{mem_mode}.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli.main(["--mode", "cpu", "--memory-mode", mem_mode, "--n-items", "6", "--out", str(out_json)])
            self.assertEqual(code, 0, msg=buf.getvalue())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "cpu-mock")
            self.assertEqual(data["comparison"]["status"], "pass")
            self.assertTrue(data["comparison"]["text_identical_vs_unfused"])
            self.assertTrue(data["comparison"]["text_identical_vs_base"])
            self.assertGreater(data["comparison"]["prob_diff_by_set"]["mock_images"]["max_abs_dp"], 0.0)
            self.assertEqual(data["comparison"]["prob_diff_by_set"]["mock_text"]["max_abs_dp"], 0.0)

        # 学習稼働中は --allow-concurrent なしで中止
        with patch.object(cli, "_running_training_pids", return_value=[99999]):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["--mode", "real-ab", "--adapter", str(self.adapter_dir)])
            self.assertIn("train_h2o_student.py", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
