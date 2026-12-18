"""2 段階解像度カスケード（施策 4）の CPU 単体・模擬テスト。実モデルの重み読込・GPU は一切使わない。"""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jevdistill import h2o_eval, ui32
from jevdistill.vision_cascade import (
    CascadeConfig,
    VisionCascade,
    compare_cascade_runs,
    detect_high_res_cues,
    image_fits_low_res,
    input_view,
    predict_with_cascade,
    resolution_context,
    sanitized_input_row,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_PIL = importlib.util.find_spec("PIL") is not None
HAVE_MLX = importlib.util.find_spec("mlx") is not None and HAVE_PIL


def _load_cli():
    path = os.path.join(ROOT, "scripts", "check_vision_cascade.py")
    spec = importlib.util.spec_from_file_location("check_vision_cascade_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeStudent:
    def __init__(self, low_p=None, high_p=None, *, fail_at=None, low_max=393216, high_max=1638400):
        self.min_pixels = 65536
        self.max_pixels = high_max
        self.low_max = low_max
        self.model = SimpleNamespace(training=False)
        self.processor = SimpleNamespace(image_processor=SimpleNamespace(max_pixels=high_max, min_pixels=65536))
        self.low_p = low_p or [0.92, 0.08]
        self.high_p = high_p or [0.96, 0.04]
        self.fail_at = fail_at
        self.prepare_calls: list[dict] = []
        self.predict_calls: list[dict] = []

    def prepare(self, row):
        self.prepare_calls.append({"max_pixels": self.max_pixels, "min_pixels": self.min_pixels, "keys": sorted(row.keys())})
        if self.fail_at == "prepare_low" and self.max_pixels <= self.low_max:
            raise RuntimeError("prepare low failed")
        if self.fail_at == "prepare_high" and self.max_pixels > self.low_max:
            raise RuntimeError("prepare high failed")
        has_img = bool(row.get("images"))
        # row に perm が試せるよう type=noul & options=["false","true"] を想定するときは反転 perm を返す
        perm = [1, 0] if ("q" not in row and row.get("type") == "noul" and row.get("options") == ["false", "true"]) else [0, 1]
        return {
            "pixel_values": f"pv@{self.max_pixels}" if has_img else None,
            "max_pixels": self.max_pixels,
            "n_tokens": (400 if self.max_pixels <= self.low_max else 1000) if has_img else 120,
            "perm": perm,
            "names": ["a", "b"],
            "label_key": (1, 2),
            "ids": [10, 20],
            "T": 1.0,
        }

    def predict(self, prep, use_vision_cache=False):
        self.predict_calls.append({
            "max_pixels": self.max_pixels,
            "min_pixels": self.min_pixels,
            "prep_max_pixels": prep["max_pixels"],
            "use_vision_cache": use_vision_cache,
        })
        if self.fail_at == "predict_low" and self.max_pixels <= self.low_max:
            raise RuntimeError("predict low failed")
        if self.fail_at == "predict_high" and self.max_pixels > self.low_max:
            raise RuntimeError("predict high failed")
        if prep["pixel_values"] is None:
            return [0.80, 0.20]
        return list(self.low_p if prep["max_pixels"] <= self.low_max else self.high_p)


class VisionCascadeCoreTest(unittest.TestCase):
    def test_default_preserves_high_res(self):
        st = _FakeStudent(low_p=[0.95, 0.05], high_p=[0.60, 0.40])
        cas = VisionCascade(st)
        self.assertFalse(cas.enabled)
        row = {"id": "r1", "images": ["missing.png"], "state": "画面", "q": {"type": "noul", "instructions": "保存されたか"}}
        p, dec = cas.predict_row(row)
        self.assertEqual(p, [0.60, 0.40])
        self.assertEqual(dec.stage, "disabled_high")
        self.assertEqual(dec.passes, 1)
        self.assertEqual(dec.used_max_pixels, 1638400)
        self.assertEqual(len(st.prepare_calls), 1)
        self.assertEqual(st.prepare_calls[0]["max_pixels"], 1638400)

        p2, dec2 = predict_with_cascade(st, row)
        self.assertEqual(p2, [0.60, 0.40])
        self.assertEqual(dec2.stage, "disabled_high")

    def test_operation_cues_force_high_even_if_low_would_be_confident(self):
        for ask in ("送信できますか", "削除してよいか", "承認するか", "申請するボタンを押せる状態か", "Can I click here?"):
            with self.subTest(ask=ask):
                st = _FakeStudent(low_p=[0.99, 0.01], high_p=[0.1, 0.9])
                _, dec = VisionCascade.opt_in(st).predict_row({
                    "id": "op", "images": ["missing.png"], "type": "noul",
                    "q": {"type": "noul", "instructions": ask}})
                self.assertEqual(dec.stage, "high_direct")
                self.assertIn("operation", dec.cues)
                self.assertEqual([r["max_pixels"] for r in st.prepare_calls], [1638400])

    def test_confident_low_res_stops_in_one_pass_and_respects_noul_perm(self):
        st = _FakeStudent(low_p=[0.93, 0.07], high_p=[0.60, 0.40])
        cas = VisionCascade.opt_in(st, min_confidence=0.88)
        row = {
            "id": "r-perm",
            "images": ["missing.png"],
            "type": "noul",
            "state": "画面",
            "question": "設定はオンか",
            "options": ["false", "true"],
        }
        p, dec = cas.predict_row(row)
        # shim 順 [0.93, 0.07] が perm=[1, 0] で row 順 [0.07, 0.93] へ戻る
        self.assertEqual(p, [0.07, 0.93])
        self.assertEqual(dec.stage, "low_accepted")
        self.assertFalse(dec.escalated)
        self.assertEqual(dec.passes, 1)
        self.assertEqual(dec.low_probs, [0.07, 0.93])
        self.assertEqual(st.max_pixels, 1638400)
        self.assertEqual(st.predict_calls[0]["max_pixels"], 393216)

    def test_low_confidence_or_margin_or_tie_escalates_and_sanitizes_stage2(self):
        # 1) 確信不足
        st = _FakeStudent(low_p=[0.75, 0.25], high_p=[0.94, 0.06])
        cas = VisionCascade.opt_in(st, min_confidence=0.88, min_margin=0.20)
        row = {
            "id": "r-esc",
            "images": ["missing.png"],
            "state": "画面",
            "q": {"type": "noul", "instructions": "エラーが出ているか"},
            "gold": [1.0, 0.0],
            "eval_tags": ["small_text"],
            "template": "error_field",
        }
        p, dec = cas.predict_row(row)
        self.assertEqual(p, [0.94, 0.06])
        self.assertTrue(dec.escalated)
        self.assertEqual(dec.stage, "escalated_high")
        self.assertEqual(dec.reason, "low_confidence")
        self.assertEqual(dec.passes, 2)
        self.assertEqual([c["max_pixels"] for c in st.prepare_calls], [393216, 1638400])
        # Stage 2 の再前処理には正解やタグが渡らないこと
        self.assertNotIn("gold", st.prepare_calls[1]["keys"])
        self.assertNotIn("eval_tags", st.prepare_calls[1]["keys"])
        self.assertNotIn("template", st.prepare_calls[1]["keys"])

        # 2) margin 不足（多肢選択で max_p >= min_confidence でも 2 位と接戦）
        st2 = _FakeStudent(low_p=[0.52, 0.45, 0.03], high_p=[0.91, 0.06, 0.03])
        cas2 = VisionCascade.opt_in(st2, min_confidence=0.50, min_margin=0.20)
        _, dec2 = cas2.predict_row({"id": "r-margin", "images": ["missing.png"], "q": {"type": "choice", "instructions": "どれか", "criteria": {"a": "1", "b": "2", "c": "3"}}})
        self.assertEqual(dec2.reason, "low_margin")
        self.assertTrue(dec2.escalated)

        # 3) 同率タイは閾値に関係なくエスカレーション
        st3 = _FakeStudent(low_p=[0.50, 0.50], high_p=[0.80, 0.20])
        cas3 = VisionCascade.opt_in(st3, min_confidence=0.40, min_margin=0.0)
        _, dec3 = cas3.predict_row({"id": "r-tie", "images": ["missing.png"], "q": {"type": "noul", "instructions": "有効か"}})
        self.assertEqual(dec3.reason, "tie_top_prob")
        self.assertTrue(dec3.escalated)

    def test_input_only_cues_pre_escalate_and_never_leak_labels_or_tags(self):
        st = _FakeStudent(low_p=[0.99, 0.01], high_p=[0.10, 0.90])
        cas = VisionCascade.opt_in(st, min_confidence=0.88, pre_escalate_fine_text=True)

        # 細字数値・進捗・Box は低解像度を通さず高解像度直行
        amount_row = {
            "id": "amt",
            "images": ["missing.png"],
            "state": "画面",
            "q": {"type": "noul", "instructions": "合計金額は予算の 70,000円 を超えているか"},
        }
        p_amt, dec_amt = cas.predict_row(amount_row)
        self.assertEqual(dec_amt.stage, "high_direct")
        self.assertTrue(dec_amt.pre_escalated)
        self.assertIn("fine_text_or_numbers", dec_amt.cues)
        self.assertEqual(dec_amt.passes, 1)
        self.assertEqual(p_amt, [0.10, 0.90])

        progress_row = {
            "id": "prog",
            "images": ["missing.png"],
            "state": "画面",
            "q": {"type": "score", "instructions": "処理の進み具合（バーの長さ）", "criteria": ["1/4", "2/4"]},
        }
        _, dec_prog = cas.predict_row(progress_row)
        self.assertEqual(dec_prog.stage, "high_direct")
        self.assertIn("progress_or_gauge", dec_prog.cues)

        box_row = {
            "id": "box",
            "images": ["missing.png"],
            "state": "画面",
            "q": {"type": "choice", "instructions": "対象ボタンの位置", "response_format": {"type": "json_schema"}},
        }
        _, dec_box = cas.predict_row(box_row)
        self.assertEqual(dec_box.stage, "high_direct")
        self.assertIn("box_or_coords", dec_box.cues)

        # リーク検査: eval_tags=["small_text","digits"], template="amount_check", gold, target, ui32 等を混ぜても
        # 入力本文が普通なら pre_escalate しない
        ordinary = {
            "id": "amount_check_leak",
            "pair_id": "digits_pair",
            "template": "amount_check",
            "source": "progress",
            "family": "small_text",
            "eval_tags": ["small_text", "digits", "heldout_template"],
            "heldout_template": True,
            "font": "other_font",
            "gold": [0.0, 1.0],
            "target": [0.1, 0.9],
            "ref": [0.2, 0.8],
            "ui32": {"business": "payment"},
            "task": "box",
            "images": ["missing.png"],
            "state": "業務アプリのスクリーンショット。",
            "q": {"type": "noul", "instructions": "画面を見て答える: 変更は保存されたか"},
        }
        self.assertEqual(detect_high_res_cues(input_view(ordinary)), ())
        self.assertEqual(
            detect_high_res_cues(input_view(ordinary)),
            detect_high_res_cues(input_view(sanitized_input_row(ordinary))),
        )
        _, dec_ord = cas.predict_row(ordinary)
        self.assertEqual(dec_ord.stage, "low_accepted")

    def test_text_only_skips_low_pass(self):
        st = _FakeStudent(low_p=[0.55, 0.45], high_p=[0.90, 0.10])
        cas = VisionCascade.opt_in(st)
        _, dec_txt = cas.predict_row({"id": "t1", "state": "文書", "q": {"type": "noul", "instructions": "承認されたか"}})
        self.assertEqual(dec_txt.stage, "text_only")
        self.assertEqual(dec_txt.passes, 1)

    @unittest.skipUnless(HAVE_PIL, "Pillow が無い")
    def test_small_native_image_skips_low_pass(self):
        st = _FakeStudent(low_p=[0.55, 0.45], high_p=[0.90, 0.10])
        cas = VisionCascade.opt_in(st)
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image

            small = os.path.join(tmp, "small.png")
            large = os.path.join(tmp, "large.png")
            boundary = os.path.join(tmp, "boundary.png")
            Image.new("RGB", (640, 480)).save(small)      # 640*480 = 307,200 <= 393,216
            Image.new("RGB", (770, 510)).save(boundary)   # ceil32 -> 800*512 = 409,600 > 393,216
            Image.new("RGB", (1280, 800)).save(large)
            self.assertTrue(image_fits_low_res([small], 393216))
            self.assertFalse(image_fits_low_res([boundary], 393216))
            self.assertFalse(image_fits_low_res([large], 393216))

            _, dec_sm = cas.predict_row({"id": "s1", "images": [small], "q": {"type": "noul", "instructions": "保存されたか"}})
            self.assertEqual(dec_sm.stage, "native_small_image")
            self.assertEqual(dec_sm.passes, 1)

    def test_exception_restores_student_and_processor_settings(self):
        for fail_at in ("prepare_low", "predict_low", "prepare_high", "predict_high"):
            st = _FakeStudent(low_p=[0.60, 0.40], high_p=[0.90, 0.10], fail_at=fail_at)
            st.min_pixels = 500000  # low_max (393216) より大きくして一時クランプ→復元も検証
            st.processor.image_processor.min_pixels = 500000
            cas = VisionCascade.opt_in(st, low_max_pixels=393216, high_max_pixels=1638400, min_confidence=0.88)
            row = {"id": "err", "images": ["missing.png"], "q": {"type": "noul", "instructions": "保存されたか"}}
            with self.assertRaises(RuntimeError):
                cas.predict_row(row)
            self.assertEqual(st.max_pixels, 1638400, fail_at)
            self.assertEqual(st.min_pixels, 500000, fail_at)
            self.assertEqual(st.processor.image_processor.max_pixels, 1638400, fail_at)
            self.assertEqual(st.processor.image_processor.min_pixels, 500000, fail_at)

        # resolution_context 単体の復元（processor が属性を変えても復元する）
        st = _FakeStudent()
        with self.assertRaises(ValueError):
            with resolution_context(st, 300000, 32768):
                st.processor.image_processor.max_pixels = 12345
                raise ValueError("boom")
        self.assertEqual(st.max_pixels, 1638400)
        self.assertEqual(st.min_pixels, 65536)
        self.assertEqual(st.processor.image_processor.max_pixels, 1638400)

    def test_h2o_eval_and_image_route_wrapper_compat(self):
        st = _FakeStudent(low_p=[0.92, 0.08], high_p=[0.97, 0.03])
        route_like = SimpleNamespace(_student=st, prepare=st.prepare, predict=st.predict)
        cas = VisionCascade.opt_in(route_like, min_confidence=0.88)
        rows = [
            {"id": "e1", "images": ["missing.png"], "state": "画面", "q": {"type": "noul", "instructions": "保存されたか"}, "gold": [1.0, 0.0]},
            {"id": "e2", "images": ["missing.png"], "state": "画面", "q": {"type": "noul", "instructions": "合計金額は 500円 以上か"}, "gold": [0.0, 1.0]},
        ]
        recs = h2o_eval.run(cas, rows)
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]["p"], [0.92, 0.08])
        self.assertEqual(recs[1]["p"], [0.97, 0.03])
        self.assertEqual(st.max_pixels, 1638400)

        # model.training=True のときは拒否
        st.model.training = True
        with self.assertRaises(RuntimeError):
            cas.predict_row(rows[0])

    def test_compare_cascade_runs_metrics(self):
        base = [
            {"id": "p0-0", "pair_id": "p0", "template": "t1", "eval_tags": ["small_text"], "gold": [1.0, 0.0], "p": [0.92, 0.08], "ms": 100.0, "n_tokens": 1000},
            {"id": "p0-1", "pair_id": "p0", "template": "t1", "eval_tags": ["small_text"], "gold": [0.0, 1.0], "p": [0.10, 0.90], "ms": 100.0, "n_tokens": 1000},
            {"id": "p1-0", "pair_id": "p1", "template": "t2", "eval_tags": [], "gold": [1.0, 0.0], "p": [0.95, 0.05], "ms": 100.0, "n_tokens": 1000},
            {"id": "p1-1", "pair_id": "p1", "template": "t2", "eval_tags": [], "gold": [0.0, 1.0], "p": [0.05, 0.95], "ms": 100.0, "n_tokens": 1000},
        ]
        # p0-1 が低解像度で高確信誤答 (0.91 で誤答) -> ペア退行 + 過信誤答脱出が検出されること
        cand_bad = [
            {"id": "p0-0", "pair_id": "p0", "template": "t1", "eval_tags": ["small_text"], "gold": [1.0, 0.0], "p": [0.90, 0.10], "ms": 40.0, "n_tokens": 400, "decision": {"stage": "low_accepted", "escalated": False, "pre_escalated": False}},
            {"id": "p0-1", "pair_id": "p0", "template": "t1", "eval_tags": ["small_text"], "gold": [0.0, 1.0], "p": [0.91, 0.09], "ms": 40.0, "n_tokens": 400, "decision": {"stage": "low_accepted", "escalated": False, "pre_escalated": False}},
            {"id": "p1-0", "pair_id": "p1", "template": "t2", "eval_tags": [], "gold": [1.0, 0.0], "p": [0.94, 0.06], "ms": 40.0, "n_tokens": 400, "decision": {"stage": "low_accepted", "escalated": False, "pre_escalated": False}},
            {"id": "p1-1", "pair_id": "p1", "template": "t2", "eval_tags": [], "gold": [0.0, 1.0], "p": [0.06, 0.94], "ms": 40.0, "n_tokens": 400, "decision": {"stage": "low_accepted", "escalated": False, "pre_escalated": False}},
        ]
        rep = compare_cascade_runs(base, cand_bad, primary_conf_threshold=0.88)
        self.assertEqual(rep["gate"]["status"], "reject")
        self.assertEqual(rep["regressions"]["pair_regressions"], ["p0"])
        self.assertEqual(rep["high_confidence_errors"]["new_high_conf_errors"], ["p0-1"])
        self.assertEqual(rep["high_confidence_errors"]["overconfident_low_res_escapes"], ["p0-1"])
        self.assertAlmostEqual(rep["speed"]["speedup_p50"], 2.5)
        self.assertEqual(rep["subgroups"]["small_text"]["regressions"], ["p0-1"])

        # p0-1 が高解像度直行で救済されれば pass すること
        cand_good = [
            {"id": "p0-0", "pair_id": "p0", "template": "t1", "eval_tags": ["small_text"], "gold": [1.0, 0.0], "p": [0.92, 0.08], "ms": 40.0, "n_tokens": 400, "decision": {"stage": "low_accepted", "escalated": False, "pre_escalated": False}},
            {"id": "p0-1", "pair_id": "p0", "template": "t1", "eval_tags": ["small_text"], "gold": [0.0, 1.0], "p": [0.10, 0.90], "ms": 95.0, "n_tokens": 1000, "decision": {"stage": "high_direct", "escalated": False, "pre_escalated": True}},
            {"id": "p1-0", "pair_id": "p1", "template": "t2", "eval_tags": [], "gold": [1.0, 0.0], "p": [0.95, 0.05], "ms": 40.0, "n_tokens": 400, "decision": {"stage": "low_accepted", "escalated": False, "pre_escalated": False}},
            {"id": "p1-1", "pair_id": "p1", "template": "t2", "eval_tags": [], "gold": [0.0, 1.0], "p": [0.05, 0.95], "ms": 40.0, "n_tokens": 400, "decision": {"stage": "low_accepted", "escalated": False, "pre_escalated": False}},
        ]
        rep_good = compare_cascade_runs(base, cand_good, primary_conf_threshold=0.88)
        self.assertEqual(rep_good["gate"]["status"], "pass")
        self.assertEqual(rep_good["regressions"]["pair_regressions"], [])
        self.assertEqual(rep_good["high_confidence_errors"]["overconfident_low_res_escapes"], [])


@unittest.skipUnless(HAVE_MLX, "mlx か Pillow が無い")
class VisionCascadeMLXCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        cls.mx = mx
        cls._prev_device = mx.default_device()
        mx.set_default_device(mx.cpu)

    @classmethod
    def tearDownClass(cls):
        cls.mx.set_default_device(cls._prev_device)

    def test_no_cache_confusion_even_when_grid_matches_between_resolutions(self):
        """低解像度と高解像度で同一画像・同一 grid になってもキャッシュキーが混同されないこと。"""
        from PIL import Image
        from jevdistill.feature_cache import FeatureCache
        from jevdistill.h2o_student import H2OStudent

        mx = self.mx
        st = object.__new__(H2OStudent)
        observed: list[tuple[int, float]] = []

        def tower(pv, grid):
            del grid
            observed.append((st.max_pixels, float(pv[0, 0].item())))
            # 意図的に解像度ごとの特徴値（低=10.0, 高=20.0）を返す
            val = 10.0 if st.max_pixels <= 393216 else 20.0
            return mx.full((2, 4), val, dtype=mx.float32), None

        tower.patch_embed = SimpleNamespace(proj=SimpleNamespace(weight=mx.zeros((1,), dtype=mx.float32)))
        st.model = SimpleNamespace(vision_tower=tower, training=False)
        st.processor = SimpleNamespace(image_processor=SimpleNamespace(to_dict=lambda: {"patch_size": 16}))
        st.min_pixels = 65536
        st.max_pixels = 1638400
        st._vision_cache = FeatureCache(16, 4 << 20)
        st._vision_disk_cache = None
        st._vision_disk_enabled = False
        st._vision_fp_cache = None
        st._processor_fp_entry = None

        with tempfile.TemporaryDirectory() as tmp:
            st.configure_disk_cache(tmp, max_bytes=4 << 20, max_count=16)
            st.set_disk_cache_enabled(True)
            img_path = os.path.join(tmp, "same.png")
            Image.new("RGB", (1024, 768), (5, 6, 7)).save(img_path)

            def prep_fn(row):
                del row
                with Image.open(img_path) as im:
                    key = st._vision_source_key([im])
                # あえて同一 shape・同一 grid にして limits の違いによる分離を厳しく試す
                pv = mx.full((2, 4), 1.0 if st.max_pixels <= 393216 else 2.0, dtype=mx.float32)
                return {"pixel_values": pv, "grid": mx.array([[1, 2, 2]]), "image_key": key, "n_tokens": 256, "perm": [0, 1]}

            def pred_fn(prep, use_vision_cache=False):
                feats = st._image_features(prep) if use_vision_cache else tower(prep["pixel_values"], prep["grid"])[0]
                v = float(feats[0, 0].item())
                # 低特徴(10.0)なら曖昧 [0.60, 0.40]、高特徴(20.0)なら確信 [0.95, 0.05]
                return [0.60, 0.40] if v < 15.0 else [0.95, 0.05]

            st.prepare = prep_fn
            st.predict = pred_fn

            cas = VisionCascade.opt_in(st, low_max_pixels=393216, high_max_pixels=1638400, min_confidence=0.88)
            row = {"id": "cache-iso", "images": [img_path], "state": "画面", "q": {"type": "noul", "instructions": "保存されたか"}}

            p1, d1 = cas.predict_row(row, use_vision_cache=True)
            self.assertEqual(p1, [0.95, 0.05])
            self.assertTrue(d1.escalated)
            self.assertEqual(len(observed), 2)
            self.assertEqual(observed[0][0], 393216)
            self.assertEqual(observed[1][0], 1638400)
            self.assertEqual(st._vision_cache.stats()["count"], 2)
            self.assertEqual(st._vision_disk_cache.writes, 2)

            # 2 回目: メモリキャッシュから低・高が混同されずそれぞれヒットすること
            p2, d2 = cas.predict_row(row, use_vision_cache=True)
            self.assertEqual(p2, [0.95, 0.05])
            self.assertEqual(d2.low_probs, [0.60, 0.40])
            self.assertEqual(len(observed), 2)
            self.assertEqual(st._vision_cache.hits, 2)

            # メモリキャッシュを消してもディスクキャッシュが解像度別に正しく引けること
            st.configure_cache(16, 4 << 20)
            p3, d3 = cas.predict_row(row, use_vision_cache=True)
            self.assertEqual(p3, [0.95, 0.05])
            self.assertEqual(d3.low_probs, [0.60, 0.40])
            self.assertEqual(len(observed), 2)
            self.assertEqual(st._vision_disk_cache.hits, 2)

    def test_prepare_without_cache_then_predict_with_cache_keeps_low_res_key(self):
        """prepare 時はキャッシュ無効でも、predict 時に低解像度コンテキストで正しいキーが使われること。"""
        from PIL import Image
        from jevdistill.feature_cache import FeatureCache
        from jevdistill.h2o_student import H2OStudent

        mx = self.mx
        st = object.__new__(H2OStudent)

        def tower(pv, grid):
            del grid
            return pv * (1.0 if st.max_pixels <= 393216 else 2.0), None

        tower.patch_embed = SimpleNamespace(proj=SimpleNamespace(weight=mx.zeros((1,), dtype=mx.float32)))
        st.model = SimpleNamespace(vision_tower=tower, training=False)
        st.processor = SimpleNamespace(image_processor=SimpleNamespace(to_dict=lambda: {"patch_size": 16}))
        st.min_pixels = 65536
        st.max_pixels = 1638400
        st._vision_cache = FeatureCache(0, 0)  # prepare 時点は無効
        st._vision_disk_cache = None
        st._vision_disk_enabled = False
        st._vision_fp_cache = None
        st._processor_fp_entry = None

        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "p.png")
            Image.new("RGB", (1024, 768)).save(img_path)

            def prep_fn(row):
                del row
                return {
                    "pixel_values": mx.full((2, 4), 1.0 if st.max_pixels <= 393216 else 2.0, dtype=mx.float32),
                    "grid": mx.array([[1, 2, 2]]),
                    "image_key": None,
                    "n_tokens": 256,
                    "perm": [0, 1],
                }

            def pred_fn(prep, use_vision_cache=False):
                feats = st._image_features(prep) if use_vision_cache else tower(prep["pixel_values"], prep["grid"])[0]
                return [0.92, 0.08] if float(feats[0, 0].item()) < 1.5 else [0.50, 0.50]

            st.prepare = prep_fn
            st.predict = pred_fn
            cas = VisionCascade.opt_in(st)
            row = {"id": "late-cache", "images": [img_path], "state": "画面", "q": {"type": "noul", "instructions": "保存されたか"}}
            prep = cas.prepare(row)
            self.assertEqual(st.max_pixels, 1638400)
            st.configure_cache(16, 4 << 20)
            p = cas.predict(prep, use_vision_cache=True)
            self.assertEqual(p, [0.92, 0.08])
            # キャッシュ登録キーに低解像度 393216 が含まれていること
            keys = list(st._vision_cache.entries.keys())
            self.assertEqual(len(keys), 1)
            self.assertEqual(keys[0][2], (65536, 393216))


class VisionCascadeCLITest(unittest.TestCase):
    def test_cli_cpu_and_compare_jsonl_and_guards(self):
        cli = _load_cli()
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "cpu_out.json")
            rc = cli.main(["--mode", "cpu", "--include-low-only", "--also-confidence-only", "--quiet", "--out", out_path])
            self.assertEqual(rc, 0)
            with open(out_path, encoding="utf-8") as f:
                data = json.load(f)
            self.assertTrue(data["default_preserves_high_res"])
            self.assertIn("hybrid@0.88", data["comparisons"])
            self.assertIn("conf_only@0.88", data["comparisons"])
            # 操作を高解像度に固定した模擬セットでは、実行時間の短縮は保証しない。
            self.assertIn(data["comparisons"]["hybrid@0.88"]["gate"]["status"], ("pass", "pass_no_speedup"))
            # conf_only は模擬ベンチの細字数値・進捗で過信誤答するため reject になること
            self.assertEqual(data["comparisons"]["conf_only@0.88"]["gate"]["status"], "reject")

            # compare-jsonl テスト
            base_j = os.path.join(tmp, "base.jsonl")
            cand_j = os.path.join(tmp, "cand.jsonl")
            cmp_out = os.path.join(tmp, "cmp.json")
            r_base = {"id": "1", "gold": [1.0, 0.0], "p": [0.9, 0.1], "ms": 100.0, "n_tokens": 1000}
            r_cand = {"id": "1", "gold": [1.0, 0.0], "p": [0.92, 0.08], "ms": 40.0, "n_tokens": 400, "decision": {"stage": "low_accepted", "escalated": False, "pre_escalated": False}}
            with open(base_j, "w", encoding="utf-8") as f:
                f.write(json.dumps(r_base) + "\n")
            with open(cand_j, "w", encoding="utf-8") as f:
                f.write(json.dumps(r_cand) + "\n")
            rc2 = cli.main(["--mode", "compare-jsonl", "--base-jsonl", base_j, "--cand-jsonl", cand_j, "--quiet", "--out", cmp_out])
            self.assertEqual(rc2, 0)
            with open(cmp_out, encoding="utf-8") as f:
                cmp_data = json.load(f)
            self.assertEqual(cmp_data["comparison"]["gate"]["status"], "pass")

        # 禁止データ領域（最終評価1000問・保留教材）の拒否
        for bad in (
            os.path.join("data", cli.FORBIDDEN_PATH_PARTS[0], "v1", "eval.jsonl"),
            "data/incoming/foo.jsonl",
        ):
            with self.assertRaises(ValueError):
                cli._assert_allowed_path(bad)

        # train_h2o_student 稼働中は gpu モードを起動拒否すること
        with patch.object(cli, "_running_training_pids", return_value=[99999]):
            with self.assertRaises(RuntimeError):
                cli.main(["--mode", "gpu"])


if __name__ == "__main__":
    unittest.main()
