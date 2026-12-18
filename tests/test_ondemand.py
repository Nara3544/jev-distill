"""jevdistill/ondemand.py と scripts/ondemand.py のオフライン CPU 模擬テスト。

実重み・GPU・通信・外部サーバー・学習は一切使わない。
MLX が無い環境（.venv）では純 Python モック試験のみを実行し、
MLX / mlx_vlm / PIL がある環境（.venv-h2o）では mx.cpu 上で小型合成 Qwen3_5 モデル試験も実行する。
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jevdistill import expert_router as er  # noqa: E402
from jevdistill import ondemand as od  # noqa: E402
from jevdistill.feature_cache import FeatureCache, source_key  # noqa: E402

HAS_MLX = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("mlx_vlm") is not None
    and importlib.util.find_spec("PIL") is not None
)


def _write_st(path: Path, tensors: dict[str, tuple[tuple[int, ...], float]]) -> None:
    header, blobs, off = {}, [], 0
    for name, (shape, val) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        b = struct.pack(f"<{n}f", *([float(val)] * n))
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def _make_base_and_registry(tmp: str, *, num_layers: int = 4) -> tuple[dict, er.Registry]:
    d = Path(tmp) / "base-model"
    d.mkdir(exist_ok=True)
    (d / ".h2o_revision").write_text("rev-ondemand-test\n", encoding="utf-8")
    (d / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": num_layers}}), encoding="utf-8")
    base = er.base_identity(str(d))
    reg = er.Registry(os.path.join(tmp, "state"))
    reg.init(base)
    return base, reg


def _make_adapter(
    tmp: str,
    name: str,
    base: dict,
    *,
    val: float = 0.1,
    rank: int = 2,
    layers: tuple[int, ...] = (0, 1),
    keys: tuple[str, ...] = ("self_attn.q_proj",),
    dim: int = 4,
) -> str:
    d = Path(tmp) / name
    d.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for i in layers:
        for k in keys:
            p = f"language_model.model.layers.{i}.{k}."
            tensors[p + "lora_a"] = ((dim, rank), val)
            tensors[p + "lora_b"] = ((rank, dim), val)
    _write_st(d / er.ADAPTER_FILE, tensors)
    cfg = {
        "base_model_dir": base["base_model_dir"],
        "base_revision": base["base_revision"],
        "lora": {
            "rank": rank,
            "scale": 2.0,
            "dropout": 0.0,
            "keys": list(keys),
            "layers": list(layers),
            "n_modules": len(layers) * len(keys),
        },
    }
    (d / er.CONFIG_FILE).write_text(json.dumps(cfg), encoding="utf-8")
    return str(d)


def _cand(adapter_dir: str, expert: str) -> dict:
    return {
        "schema_version": 1,
        "expert": expert,
        "adapter_dir": adapter_dir,
        "adapter_sha256": er.sha256_file(os.path.join(adapter_dir, er.ADAPTER_FILE)),
        "status": "candidate",
    }


def _make_png(path: Path, color: tuple[int, int, int] = (10, 20, 30)) -> Path:
    """外部依存なし（PIL 不要）で有効な 2x2 PNG を生成する。"""
    import zlib

    w, h = 2, 2
    raw = b"".join(b"\x00" + bytes(color) * w for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


class _FakeStudent:
    """MLX 無し環境向けの純 Python モック生徒。"""

    def __init__(self, model_dir: str = "base-model"):
        self.model_dir = model_dir
        self.model = SimpleNamespace(training=False, eval_calls=0, eval=lambda: setattr(self.model, "eval_calls", self.model.eval_calls + 1))
        self.cache_labels = False
        self._vision_cache = FeatureCache(0, 0)
        self._labels = {}
        self.lora_config = None
        self.delay = 0.0
        self.inside = 0
        self.max_inside = 0
        self.prepare_calls = 0
        self.predict_calls = 0
        self.vision_tower_calls = 0
        self.active_tag = "base"

    def configure_cache(self, count=256, budget=256 << 20):
        self._vision_cache = FeatureCache(count, budget)

    def prepare(self, row: dict) -> dict:
        self.prepare_calls += 1
        typ = row.get("type") or row.get("q", {}).get("type", "choice")
        if typ == "noul" and row.get("options") == ["false", "true"]:
            perm = [1, 0]
            names = ["true", "false"]
        else:
            opts = row.get("options") or list((row.get("q") or {}).get("criteria", {}).keys()) or ["a", "b"]
            perm = list(range(len(opts)))
            names = [str(x) for x in opts]
        return {
            "ids": [1, 2, 3, 4],
            "pixel_values": row.get("images") or None,
            "perm": perm,
            "names": names,
            "n_tokens": 4,
            "row_ref": row,
        }

    def predict(self, prep: dict, use_vision_cache: bool = False) -> list[float]:
        self.inside += 1
        self.max_inside = max(self.max_inside, self.inside)
        try:
            if self.delay:
                time.sleep(self.delay)
            self.predict_calls += 1
            imgs = prep.get("pixel_values")
            if imgs and use_vision_cache and self._vision_cache.enabled:
                key = tuple(imgs)
                if self._vision_cache.get(key) is None:
                    self.vision_tower_calls += 1
                    self._vision_cache.put(key, _FakeBytes(64))
            elif imgs:
                self.vision_tower_calls += 1
            # shim 順のダミー確率（tag ごとに少し異なる値を返す）
            if self.active_tag != "base":
                p = [0.8, 0.2]
            else:
                p = [0.75, 0.25]
            n = len(prep["perm"])
            if n == 2:
                return p
            raw = [1.0 / n] * n
            return raw
        finally:
            self.inside -= 1


class _FakeBytes:
    def __init__(self, nbytes: int):
        self.nbytes = nbytes


class _FakeBackend(er.Backend):
    def __init__(self, ident: dict, student: _FakeStudent):
        self.ident = ident
        self.student = student
        self.applied = None
        self.released = []

    def identity(self):
        return self.ident

    def check_inference(self):
        if self.student.model.training:
            raise RuntimeError("training")

    def prepare(self, row):
        return self.student.prepare(row)

    def predict(self, prep, use_vision_cache=False):
        return self.student.predict(prep, use_vision_cache=use_vision_cache)

    def load(self, adapter_path, cfg):
        return {"sha": er.sha256_file(adapter_path), "expert_val": cfg["lora"]["rank"]}

    def apply(self, handle):
        self.applied = handle
        if handle is None:
            self.student.active_tag = "base"
        else:
            self.student.active_tag = handle["sha"]

    def is_base(self):
        return self.applied is None

    def release(self, handle):
        self.released.append(handle["sha"])


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.img = _make_png(Path(self.tmp) / "screen.png")

    def test_validate_row_text_and_local_image(self):
        text_row = {"id": "t1", "type": "noul", "state": "s", "question": "q?", "options": ["false", "true"]}
        out = od.validate_row(text_row)
        self.assertEqual(out["id"], "t1")

        rel_row = {"type": "noul", "state": "s", "question": "q?", "options": ["false", "true"], "images": ["screen.png"]}
        out_img = od.validate_row(rel_row, base_dir=self.tmp)
        self.assertEqual(out_img["images"], [str(self.img)])

    def test_validate_row_rejects_remote_urls_and_missing(self):
        base = {"type": "noul", "state": "s", "question": "q?", "options": ["false", "true"]}
        for bad_img in (
            ["https://example.com/a.png"],
            ["http://127.0.0.1/a.png"],
            ["data:image/png;base64,AAAA"],
            ["file:///tmp/a.png"],
            ["no_such_file.png"],
        ):
            with self.assertRaises(od.OnDemandInputError):
                od.validate_row({**base, "images": bad_img}, base_dir=self.tmp)

        with self.assertRaises(od.OnDemandInputError):
            od.validate_row({**base, "images": [str(self.img)] * 5}, max_images=4)

    def test_envelope_split(self):
        r, task, opts = od.split_request_envelope({"task": "ja", "row": {"a": 1}, "reuse_prefix": False})
        self.assertEqual((r, task, opts), ({"a": 1}, "ja", {"reuse_prefix": False, "use_vision_cache": True}))
        with self.assertRaises(od.OnDemandInputError):
            od.split_request_envelope({"row": {"a": 1}, "unknown": 1})


class TestPrefixCacheUnit(unittest.TestCase):
    def test_longest_match_scope_isolation_and_lru_eviction(self):
        pc = od.PrefixCache(max_entries=2, max_bytes=100)
        self.assertTrue(pc.put(("base", None), (1, 2, 3), None, [[1]], 40))
        self.assertTrue(pc.put(("base", None), (1, 2, 3, 4, 5), None, [[2]], 40))
        # 同じ scope では最長一致を選ぶ
        m = pc.match(("base", None), [1, 2, 3, 4, 5, 6])
        self.assertIsNotNone(m)
        self.assertEqual(m.prefix_ids, (1, 2, 3, 4, 5))
        # 別 scope（別画像や別 LoRA）では当たらない
        self.assertIsNone(pc.match(("lora", None), [1, 2, 3, 4, 5, 6]))
        self.assertIsNone(pc.match(("base", ("img", b"x", ())), [1, 2, 3, 4, 5, 6]))
        # 完全一致長（n == plen）には当てない（末尾トークン計算が要るため）
        self.assertEqual(pc.match(("base", None), [1, 2, 3, 4, 5]).prefix_ids, (1, 2, 3))
        # バイト上限と件数上限での追い出し
        self.assertTrue(pc.put(("base", None), (9, 9), None, [[3]], 40))
        st = pc.stats()
        self.assertLessEqual(st["count"], 2)
        self.assertLessEqual(st["bytes"], 100)
        self.assertGreaterEqual(st["evictions"], 1)
        # 上限超過は保存しない
        self.assertFalse(pc.put(("base", None), (8, 8), None, [[4]], 200))
        self.assertEqual(pc.stats()["oversize"], 1)

    def test_compute_prefix_split_hint_text_and_image(self):
        # 簡易文字単位 encode と擬似 H2OPrompt で _compute_prefix_split_hint を確認
        def enc(s):
            return [ord(c) for c in s]

        class FakePrompt:
            vision_slot = "<|vision_start|><|image_pad|><|vision_end|>"

            def text_prompt(self, state, q):
                return f"sys\nrecord: {state}\nquestion: {q['instructions']}\nAnswer:", ["true", "false"], ["A", "B"]

            def image_prompt(self, state, q, n_images):
                return f"sys\n{self.vision_slot * n_images}record: {state}\nquestion: {q['instructions']}\nAnswer:", ["true", "false"], ["A", "B"]

        st = SimpleNamespace(prompt=FakePrompt(), encode=enc)
        row_t = {"type": "noul", "state": "hello", "question": "q1", "options": ["false", "true"]}
        text, _, _ = st.prompt.text_prompt("hello", {"instructions": "q1"})
        hint_t = od._compute_prefix_split_hint(st, row_t, {"ids": enc(text)})
        self.assertEqual(hint_t, len(enc("sys\nrecord: hello")))

        row_i = {"type": "noul", "state": "imgstate", "question": "q2", "options": ["false", "true"], "images": ["a.png"]}
        # <|vision_end|> の最後が 999 で、画像パッドが展開された ids を模す
        def enc_img(s):
            return [998, 997, 999] if s == FakePrompt.vision_slot else [ord(c) for c in s]

        st_i = SimpleNamespace(prompt=FakePrompt(), encode=enc_img)
        ids_i = [115, 121, 115, 10, 998, 997, 997, 997, 999] + enc("record: imgstate\nquestion: q2\nAnswer:")
        hint_i = od._compute_prefix_split_hint(st_i, row_i, {"ids": ids_i})
        self.assertEqual(hint_i, 9 + len(enc("record: imgstate")))


class TestLifecycleAndConcurrency(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.img = _make_png(Path(self.tmp) / "ui.png")
        self.base, self.reg = _make_base_and_registry(self.tmp)

    def test_default_operation_resolution_and_fallback(self):
        from unittest.mock import patch
        st = _FakeStudent()
        st.max_pixels = 1638400
        limits = []
        def prediction(prep, use_vision_cache=False):
            limits.append(st.max_pixels)
            return [0.6, 0.4]
        st.predict = prediction
        row = dict(type="choice", state="画面", question="送信できますか", options=["はい","いいえ"], images=[str(self.img)])
        with od.OnDemandEngine(od.OnDemandConfig(idle_unload_s=None), student_factory=lambda: st,
                               mlx_set_cache_limit_fn=lambda _: None, mlx_clear_cache_fn=lambda: None) as eng:
            with patch("jevdistill.vision_cascade.image_fits_low_res", return_value=False):
                self.assertEqual(eng.predict(row)["cache"]["resolution_stage"], "high_direct")
                row["question"] = "背景は白いですか"
                self.assertEqual(eng.predict(row)["cache"]["resolution_stage"], "escalated_high")
                self.assertEqual(st.max_pixels, 1638400)
                eng.config.adaptive_resolution = False
                self.assertNotIn("resolution_stage", eng.predict(row)["cache"])
        self.assertEqual(limits, [1638400, 393216, 1638400, 1638400])

    def test_lazy_load_mlx_limit_cache_flags_and_factory_injection(self):
        created = []
        limits = []
        cleared = []

        def make_student():
            st = _FakeStudent()
            created.append(st)
            return st

        cfg = od.OnDemandConfig(idle_unload_s=None, vision_cache_count=8, vision_cache_bytes=128)
        eng = od.OnDemandEngine(
            cfg,
            student_factory=make_student,
            mlx_set_cache_limit_fn=limits.append,
            mlx_clear_cache_fn=lambda: cleared.append(1),
        )
        # 初期化時点では生成関数を呼ばない
        self.assertEqual(len(created), 0)
        self.assertFalse(eng.is_loaded)

        row = {"id": "q1", "type": "noul", "state": "s", "question": "ok?", "options": ["false", "true"], "images": [str(self.img)]}
        r1 = eng.predict(row)
        self.assertEqual(len(created), 1)
        self.assertTrue(eng.is_loaded)
        self.assertEqual(limits, [1 << 30])  # 既定 1 GiB
        self.assertTrue(created[0].cache_labels)
        self.assertEqual(created[0]._vision_cache.count, 8)
        self.assertEqual(created[0]._vision_cache.budget, 128)
        # options=["false", "true"] 順に unpermute されている（shim 順 [0.75, 0.25] -> [0.25, 0.75]）
        self.assertEqual(r1["p"], [0.25, 0.75])
        self.assertFalse(r1["cache"]["vision_hit"])

        r2 = eng.predict(row)
        self.assertTrue(r2["cache"]["vision_hit"])
        self.assertEqual(created[0].vision_tower_calls, 1)

        # unload 後に再要求すると工場関数から再生成される
        self.assertTrue(eng.unload())
        self.assertFalse(eng.is_loaded)
        self.assertEqual(len(cleared), 1)
        eng.predict(row)
        self.assertEqual(len(created), 2)

        # close 後は再要求を拒否する
        eng.close()
        self.assertTrue(eng.is_closed)
        with self.assertRaises(od.OnDemandClosed):
            eng.predict(row)

    def test_idle_unload_timer_and_maybe_unload(self):
        now = [100.0]
        cleared = []
        eng = od.OnDemandEngine(
            od.OnDemandConfig(idle_unload_s=10.0),
            student_factory=_FakeStudent,
            mlx_set_cache_limit_fn=lambda _: None,
            mlx_clear_cache_fn=lambda: cleared.append(1),
            clock_fn=lambda: now[0],
        )
        self.addCleanup(eng.close)
        row = {"type": "noul", "state": "s", "question": "ok?", "options": ["false", "true"]}
        eng.predict(row)
        self.assertTrue(eng.is_loaded)
        now[0] = 105.0
        self.assertFalse(eng.maybe_unload())
        self.assertTrue(eng.is_loaded)
        now[0] = 110.5
        self.assertTrue(eng.maybe_unload())
        self.assertFalse(eng.is_loaded)
        self.assertEqual(eng.status()["stats"]["idle_unloads"], 1)
        self.assertGreaterEqual(len(cleared), 1)

        # 実タイマーでの自動解放も確かめる
        eng_timer = od.OnDemandEngine(
            od.OnDemandConfig(idle_unload_s=0.05),
            student_factory=_FakeStudent,
            mlx_set_cache_limit_fn=lambda _: None,
            mlx_clear_cache_fn=lambda: cleared.append(1),
        )
        self.addCleanup(eng_timer.close)
        eng_timer.predict(row)
        self.assertTrue(eng_timer.is_loaded)
        deadline = time.monotonic() + 2.0
        while eng_timer.is_loaded and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(eng_timer.is_loaded)
        self.assertGreaterEqual(eng_timer.status()["stats"]["idle_unloads"], 1)

    def test_concurrency_serialization_and_busy(self):
        st = _FakeStudent()
        st.delay = 0.005
        eng = od.OnDemandEngine(
            od.OnDemandConfig(idle_unload_s=None, max_pending=32),
            student_factory=lambda: st,
            mlx_set_cache_limit_fn=lambda _: None,
        )
        self.addCleanup(eng.close)
        row = {"type": "noul", "state": "s", "question": "ok?", "options": ["false", "true"]}
        errs, outs = [], []

        def worker():
            try:
                outs.append(eng.predict(row)["p"])
            except Exception as e:  # pragma: no cover
                errs.append(e)

        ts = [threading.Thread(target=worker) for _ in range(12)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(errs, [])
        self.assertEqual(len(outs), 12)
        self.assertEqual(st.max_inside, 1)

        # max_pending=1 で競合時に OnDemandBusy
        gate, entered = threading.Event(), threading.Event()
        st2 = _FakeStudent()
        orig_pred = st2.predict

        def slow_pred(prep, use_vision_cache=False):
            entered.set()
            gate.wait(5)
            return orig_pred(prep, use_vision_cache=use_vision_cache)

        st2.predict = slow_pred
        eng2 = od.OnDemandEngine(
            od.OnDemandConfig(idle_unload_s=None, max_pending=1),
            student_factory=lambda: st2,
            mlx_set_cache_limit_fn=lambda _: None,
        )
        self.addCleanup(eng2.close)
        t = threading.Thread(target=eng2.predict, args=(row,))
        t.start()
        entered.wait(5)
        with self.assertRaises(od.OnDemandBusy):
            eng2.predict(row)
        gate.set()
        t.join()
        self.assertEqual(eng2.status()["stats"]["busy"], 1)

    def test_expert_router_integration_and_training_guard(self):
        d_ja = _make_adapter(self.tmp, "ja-lora", self.base)
        e_ja, _ = self.reg.submit(_cand(d_ja, "ja"))
        self.reg.approve(e_ja["id"], "tester", e_ja["adapter_sha256"])

        holder = {}

        def make_student():
            st = _FakeStudent()
            holder["st"] = st
            return st

        eng = od.OnDemandEngine(
            od.OnDemandConfig(idle_unload_s=None),
            registry=self.reg,
            student_factory=make_student,
            backend_factory=lambda s: _FakeBackend(self.base, s),
            mlx_set_cache_limit_fn=lambda _: None,
        )
        self.addCleanup(eng.close)

        ja_row = {"type": "noul", "state": "受信メール: 明日の会議について確認です。", "question": "返信が必要ですか", "options": ["false", "true"]}
        en_row = {"type": "noul", "state": "Invoice matches.", "question": "Consistent?", "options": ["false", "true"]}

        # decide はロード前でも使える
        self.assertEqual(eng.decide(ja_row).expert, "ja")
        self.assertFalse(eng.is_loaded)

        r_ja = eng.predict(ja_row)
        self.assertEqual(r_ja["decision"]["expert"], "ja")
        self.assertEqual(r_ja["p"], [0.2, 0.8])  # active_tag != base なので [0.8, 0.2] -> unpermute [0.2, 0.8]

        r_en = eng.predict(en_row)
        self.assertEqual(r_en["decision"]["expert"], er.BASE)
        self.assertEqual(r_en["p"], [0.25, 0.75])

        # 学習モードでは推論を拒否
        holder["st"].model.training = True
        with self.assertRaises(RuntimeError):
            eng.predict(en_row)


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.img = _make_png(Path(self.tmp) / "shot.png")
        self.base, self.reg = _make_base_and_registry(self.tmp)
        d_ja = _make_adapter(self.tmp, "ja-lora", self.base)
        e_ja, _ = self.reg.submit(_cand(d_ja, "ja"))
        self.reg.approve(e_ja["id"], "tester", e_ja["adapter_sha256"])

    def _run_cli(self, argv: list[str], *, stdin_text: str | None = None, **kw) -> tuple[int, str, str]:
        spec = importlib.util.spec_from_file_location("ondemand_cli", ROOT / "scripts" / "ondemand.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out, err = io.StringIO(), io.StringIO()
        old_stdin = sys.stdin
        if stdin_text is not None:
            sys.stdin = io.StringIO(stdin_text)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = mod.main(argv, **kw)
        finally:
            sys.stdin = old_stdin
        return code, out.getvalue(), err.getvalue()

    def test_route_and_load_model_gate(self):
        rows_path = Path(self.tmp) / "rows.jsonl"
        rows = [
            {"id": "j1", "type": "noul", "state": "受信メール: 確認お願いします。", "question": "対応が必要か", "options": ["false", "true"]},
            {"id": "i1", "type": "noul", "state": "画面", "question": "保存されたか", "options": ["false", "true"], "images": ["shot.png"]},
        ]
        rows_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

        code, out, _ = self._run_cli(["route", "--input", str(rows_path), "--state-dir", self.reg.state_dir])
        self.assertEqual(code, 0)
        lines = [json.loads(l) for l in out.splitlines()]
        self.assertEqual([l["decision"]["expert"] for l in lines], ["ja", "base"])  # image 未登録なので base

        # --load-model なしでは読まない
        code, _, err = self._run_cli(["predict", "--input", str(rows_path)])
        self.assertEqual(code, 2)
        self.assertIn("--load-model", err)

    def test_predict_streaming_jsonl_and_control_cmds(self):
        stdin_lines = "\n".join([
            json.dumps({"cmd": "ping"}),
            json.dumps({"id": "a", "type": "noul", "state": "確認メールです。", "question": "返信するか", "options": ["false", "true"]}),
            json.dumps({"id": "b", "row": {"type": "noul", "state": "画面", "question": "保存?", "options": ["false", "true"], "images": [str(self.img)]}, "reuse_prefix": False}),
            json.dumps({"cmd": "status"}),
            json.dumps({"cmd": "unload"}),
            json.dumps({"id": "bad", "type": "noul", "state": "x", "question": "y", "options": ["false", "true"], "images": ["https://evil.example/a.png"]}),
        ]) + "\n"

        code, out, _ = self._run_cli(
            ["predict", "--input", "-", "--state-dir", self.reg.state_dir, "--idle-unload-s", "0"],
            stdin_text=stdin_lines,
            student_factory=_FakeStudent,
            backend_factory=lambda s: _FakeBackend(self.base, s),
            mlx_set_cache_limit_fn=lambda _: None,
            mlx_clear_cache_fn=lambda: None,
        )
        self.assertEqual(code, 1)  # 最後の URL 行がエラーになったため 1
        recs = [json.loads(l) for l in out.splitlines()]
        self.assertEqual(recs[0], {"ok": True, "cmd": "ping", "loaded": False})
        self.assertEqual((recs[1]["id"], recs[1]["ok"], recs[1]["decision"]["expert"]), ("a", True, "ja"))
        self.assertEqual((recs[2]["id"], recs[2]["ok"]), ("b", True))
        self.assertTrue(recs[3]["status"]["loaded"])
        self.assertEqual(recs[4], {"ok": True, "cmd": "unload", "released": True})
        self.assertFalse(recs[5]["ok"])
        self.assertIn("OnDemandInputError", recs[5]["error"])


@unittest.skipUnless(HAS_MLX, "MLX / mlx_vlm / PIL が無い")
class TestMLXOnDemandCPU(unittest.TestCase):
    """mx.cpu 上で小型合成 Qwen3_5 LanguageModel + KVCache + ArraysCache + LoRALinear を動かして厳密一致を検証する。"""

    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        cls.mx = mx
        cls._prev_device = mx.default_device()
        mx.set_default_device(mx.cpu)
        cls._prev_limit = mx.set_cache_limit(1 << 30)

    @classmethod
    def tearDownClass(cls):
        cls.mx.set_cache_limit(cls._prev_limit)
        cls.mx.set_default_device(cls._prev_device)

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.base, self.reg = _make_base_and_registry(self.tmp, num_layers=4)
        self.img1 = _make_png(Path(self.tmp) / "img1.png", (20, 40, 60))
        self.img2 = _make_png(Path(self.tmp) / "img2.png", (200, 10, 10))

    def _build_synthetic_student(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.models.base import InputEmbeddingsFeatures
        from mlx_vlm.models.qwen3_5.config import TextConfig
        from mlx_vlm.models.qwen3_5.language import LanguageModel
        from PIL import Image

        mx.random.seed(7)
        cfg = TextConfig(
            model_type="qwen3_5_text",
            hidden_size=16,
            intermediate_size=32,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            linear_conv_kernel_dim=2,
            num_hidden_layers=4,
            num_attention_heads=4,
            rms_norm_eps=1e-6,
            vocab_size=64,
            num_key_value_heads=2,
            max_position_embeddings=512,
            tie_word_embeddings=True,
            head_dim=4,
            rope_parameters={"type": "default", "mrope_section": [1, 1, 2], "rope_theta": 10000.0, "partial_rotary_factor": 1.0},
            full_attention_interval=4,
        )
        lm = LanguageModel(cfg)
        lm.eval()
        # 合成モデルの出力が定数にならないよう埋め込みを適度な乱数で初期化
        lm.model.embed_tokens.weight = mx.random.normal((64, 16)) * 0.2
        mx.eval(lm.parameters())

        calls = {"vision": 0, "lm_lens": [], "caches": []}

        class _TrackedInner:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def __call__(self, inputs, inputs_embeds=None, mask=None, cache=None, position_ids=None, **kw):
                calls["lm_lens"].append(int(inputs.shape[1]))
                calls["caches"].append(cache is None)
                return self._inner(
                    inputs,
                    inputs_embeds=inputs_embeds,
                    mask=mask,
                    cache=cache,
                    position_ids=position_ids,
                    **kw,
                )

        lm_proxy = SimpleNamespace(
            model=_TrackedInner(lm.model),
            make_cache=lm.make_cache,
            eval=lm.eval,
            layers=lm.layers,
        )

        class SynthModel:
            def __init__(self):
                self.training = False
                self.language_model = lm_proxy
                self.vision_tower = SimpleNamespace(
                    patch_embed=SimpleNamespace(proj=SimpleNamespace(weight=mx.zeros((1,), dtype=mx.float32)))
                )

            def eval(self):
                self.training = False
                lm.eval()

            def get_input_embeddings(self, input_ids, pixel_values=None, **kw):
                emb = lm.model.embed_tokens(input_ids)
                if pixel_values is not None:
                    feats = kw.get("cached_image_features")
                    if feats is None:
                        calls["vision"] += 1
                        feats = mx.broadcast_to(pixel_values[:1, :16], (2, 16))
                    # 先頭 2 トークンを画像特徴で差し替え
                    prefix = emb[:, :1]
                    mid = feats[None, :2]
                    tail = emb[:, 3:]
                    emb = mx.concatenate([prefix, mid, tail], axis=1)
                n = int(input_ids.shape[1])
                pos = mx.arange(n, dtype=mx.int32)[None]
                pos = mx.broadcast_to(pos[None], (3, 1, n))
                return InputEmbeddingsFeatures(inputs_embeds=emb, position_ids=pos)

        class SynthStudent:
            def __init__(self, model_dir):
                self.model_dir = model_dir
                self.model = SynthModel()
                self.lm = lm_proxy
                self.embed = lm.model.embed_tokens
                self.lora_config = None
                self.cache_labels = False
                self._labels = {}
                self._label_weights = None
                self.min_pixels = 65536
                self.max_pixels = 1638400
                self.processor = SimpleNamespace(image_processor=SimpleNamespace(to_dict=lambda: {"patch_size": 16}))
                self._vision_cache = FeatureCache(256, 256 << 20)

            def configure_cache(self, count=256, budget=256 << 20):
                self._vision_cache = FeatureCache(count, budget)

            def _image_features(self, prep):
                key = prep["image_key"]
                if self._vision_cache.enabled and key is not None:
                    cached = self._vision_cache.get(key)
                    if cached is not None:
                        return cached
                calls["vision"] += 1
                feats = mx.broadcast_to(prep["pixel_values"][:1, :16], (2, 16))
                mx.eval(feats)
                if self._vision_cache.enabled and key is not None:
                    self._vision_cache.put(key, feats)
                return feats

            def label_rows(self, prep):
                tok = prep["label_tok"]
                key = prep["label_key"]
                if self.cache_labels and key in self._labels:
                    return self._labels[key]
                rows = self.embed.weight[tok].astype(mx.float32)
                if self.cache_labels:
                    mx.eval(rows)
                    self._labels[key] = rows
                return rows

            def prepare(self, row):
                # 決定的なトークン列を作る（_prefix_split_hint は state 部分のみ）
                state_toks = [((ord(c) % 40) + 10) for c in row.get("state", "")]
                q_toks = [((ord(c) % 40) + 10) for c in row.get("question", "")]
                imgs = row.get("images") or []
                if imgs:
                    pils = [Image.open(p).convert("RGB") for p in imgs]
                    skey = source_key(pils, (self.min_pixels, self.max_pixels), "synth-proc") if self._vision_cache.enabled else None
                    # 画像 1 枚あたり一定の pixel_values 特徴（画像ごとに値が違う）
                    pix = mx.full((2, 16), float(sum(pils[0].tobytes())) / 1000.0, dtype=mx.float32)
                    grid = mx.array([[1, 2, 2]], dtype=mx.int32)
                    ids = [1, 5, 5, 2, *state_toks, *q_toks]
                    hint = 4 + len(state_toks)
                else:
                    pils = []
                    skey = None
                    pix = None
                    grid = None
                    ids = [1, *state_toks, *q_toks]
                    hint = 1 + len(state_toks)
                perm = [1, 0] if row.get("options") == ["false", "true"] else [0, 1]
                return {
                    "ids": ids,
                    "pixel_values": pix,
                    "grid": grid,
                    "image_key": skey,
                    "label_key": (60, 61),
                    "label_tok": mx.array([60, 61], dtype=mx.int32),
                    "names": ["true", "false"] if perm == [1, 0] else row["options"],
                    "T": 0.8 if not imgs else 1.0,
                    "perm": perm,
                    "n_tokens": len(ids),
                    "_prefix_split_hint": hint,
                }

        return SynthStudent(str(Path(self.tmp) / "base-model")), calls

    def test_single_shot_text_and_multimodal_prefix_parity(self):
        mx = self.mx
        st_ref, _ = self._build_synthetic_student()
        eng_ref = od.OnDemandEngine(
            od.OnDemandConfig(
                model_dir=st_ref.model_dir,
                prefix_cache_entries=0,
                vision_cache_count=0,
                vision_cache_bytes=0,
                single_shot_no_cache=False,  # 常に make_cache() 経路
                idle_unload_s=None,
            ),
            student_factory=lambda: st_ref,
        )
        self.addCleanup(eng_ref.close)

        st_opt, calls = self._build_synthetic_student()
        eng_opt = od.OnDemandEngine(
            od.OnDemandConfig(
                model_dir=st_opt.model_dir,
                prefix_cache_entries=2,
                prefix_min_tokens=8,
                vision_cache_count=4,
                vision_cache_bytes=1 << 20,
                single_shot_no_cache=True,
                idle_unload_s=None,
            ),
            student_factory=lambda: st_opt,
        )
        self.addCleanup(eng_opt.close)

        # 1) 単発 cache=None 経路の一致検証
        short_row = {"type": "noul", "state": "abc", "question": "q1", "options": ["false", "true"]}
        r_ref = eng_ref.predict(short_row, reuse_prefix=False)
        r_opt = eng_opt.predict(short_row, reuse_prefix=False)
        self.assertTrue(r_opt["cache"]["single_shot_no_cache"])
        self.assertTrue(calls["caches"][-1])  # cache=None が渡った
        self.assertLessEqual(max(abs(a - b) for a, b in zip(r_ref["p"], r_opt["p"])), 1e-6)

        # 2) 画像 + 文章の 3 問連続再利用（vision_cache + LM prefix cache）
        shared_state = "shared_long_record_header_" + "X" * 16
        img_rows = [
            {"type": "noul", "state": shared_state, "question": f"question_{i}", "options": ["false", "true"], "images": [str(self.img1)]}
            for i in range(3)
        ]
        calls["vision"] = 0
        calls["lm_lens"].clear()
        for i, row in enumerate(img_rows):
            p_ref = eng_ref.predict(row)["p"]
            res = eng_opt.predict(row)
            self.assertLessEqual(max(abs(a - b) for a, b in zip(p_ref, res["p"])), 1e-6)
            if i == 0:
                self.assertFalse(res["cache"]["vision_hit"])
                self.assertFalse(res["cache"]["prefix_hit"])
                self.assertTrue(res["cache"]["prefix_saved"])
            else:
                self.assertTrue(res["cache"]["vision_hit"])
                self.assertTrue(res["cache"]["prefix_hit"])
        # vision_tower は 1 回だけ、2・3 問目は短い tail だけ prefill
        self.assertEqual(calls["vision"], 1)
        self.assertLess(calls["lm_lens"][-1], 20)
        self.assertEqual(eng_opt.status()["mlx_cache_limit_bytes"], 1 << 30)

        # 3) 別画像では vision も prefix も誤ヒットせず、値も一致する
        other_img = {"type": "noul", "state": shared_state, "question": "question_1", "options": ["false", "true"], "images": [str(self.img2)]}
        p_ref2 = eng_ref.predict(other_img)["p"]
        res2 = eng_opt.predict(other_img)
        self.assertFalse(res2["cache"]["vision_hit"])
        self.assertFalse(res2["cache"]["prefix_hit"])
        self.assertLessEqual(max(abs(a - b) for a, b in zip(p_ref2, res2["p"])), 1e-6)

        # 4) _prefix_split_hint 無し + 小チャンク分割 (prefill_chunk=12) でも 2問目保存 -> 3問目ヒットし値が一致する
        st_lcp, _ = self._build_synthetic_student()
        orig_prep = st_lcp.prepare

        def prep_no_hint(r):
            p = orig_prep(r)
            p.pop("_prefix_split_hint", None)
            return p

        st_lcp.prepare = prep_no_hint
        eng_lcp = od.OnDemandEngine(
            od.OnDemandConfig(
                model_dir=st_lcp.model_dir,
                prefix_cache_entries=2,
                prefix_min_tokens=10,
                prefill_chunk=12,
                idle_unload_s=None,
            ),
            student_factory=lambda: st_lcp,
        )
        self.addCleanup(eng_lcp.close)
        lcp_rows = [
            {"type": "noul", "state": "chunked_shared_" + "Z" * 20, "question": f"ask_{k}", "options": ["false", "true"]}
            for k in range(3)
        ]
        r_a = eng_lcp.predict(lcp_rows[0])
        r_b = eng_lcp.predict(lcp_rows[1])
        r_c = eng_lcp.predict(lcp_rows[2])
        self.assertFalse(r_a["cache"]["prefix_saved"])
        self.assertTrue(r_b["cache"]["prefix_saved"])
        self.assertTrue(r_c["cache"]["prefix_hit"])
        for row, got in zip(lcp_rows, (r_a, r_b, r_c)):
            self.assertLessEqual(max(abs(a - b) for a, b in zip(eng_ref.predict(row)["p"], got["p"])), 1e-6)

    def test_lora_switch_isolates_prefix_cache_with_real_mlx_backend(self):
        mx = self.mx
        from mlx_vlm.trainer.peft import LoRALinear

        # ja 用の実 LoRA ファイル（self_attn.o_proj は 16x16、層 3 が full attention）
        d_ja = Path(self.tmp) / "ja-mlx"
        d_ja.mkdir()
        w = {
            "language_model.model.layers.3.self_attn.o_proj.lora_a": mx.full((16, 2), 0.15, dtype=mx.float32),
            "language_model.model.layers.3.self_attn.o_proj.lora_b": mx.full((2, 16), 0.15, dtype=mx.float32),
        }
        mx.save_safetensors(str(d_ja / er.ADAPTER_FILE), w)
        (d_ja / er.CONFIG_FILE).write_text(
            json.dumps({
                "base_model_dir": self.base["base_model_dir"],
                "base_revision": self.base["base_revision"],
                "lora": {"rank": 2, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.o_proj"], "layers": [3], "n_modules": 1},
            }),
            encoding="utf-8",
        )
        e_ja, _ = self.reg.submit(_cand(str(d_ja), "ja"))
        self.reg.approve(e_ja["id"], "tester", e_ja["adapter_sha256"])

        st_ref, _ = self._build_synthetic_student()
        eng_ref = od.OnDemandEngine(
            od.OnDemandConfig(model_dir=st_ref.model_dir, prefix_cache_entries=0, idle_unload_s=None),
            registry=self.reg,
            student_factory=lambda: st_ref,
        )
        self.addCleanup(eng_ref.close)

        st_opt, _ = self._build_synthetic_student()
        eng_opt = od.OnDemandEngine(
            od.OnDemandConfig(model_dir=st_opt.model_dir, prefix_cache_entries=4, prefix_min_tokens=8, idle_unload_s=None),
            registry=self.reg,
            student_factory=lambda: st_opt,
        )
        self.addCleanup(eng_opt.close)

        base_row = {"type": "noul", "state": "Shared record " + "A" * 20, "question": "Question 1?", "options": ["false", "true"]}
        ja_row1 = {"type": "noul", "state": "日本語の長い記録 " + "あ" * 20, "question": "質問その1ですか", "options": ["false", "true"]}
        ja_row2 = {"type": "noul", "state": "日本語の長い記録 " + "あ" * 20, "question": "質問その2ですか", "options": ["false", "true"]}
        ja_on_base_state = {"type": "noul", "state": "Shared record " + "A" * 20, "question": "これは日本語の質問ですか", "options": ["false", "true"]}

        # 英語(base) -> 保存
        r_base = eng_opt.predict(base_row)
        self.assertEqual(r_base["decision"]["expert"], er.BASE)
        self.assertTrue(r_base["cache"]["prefix_saved"])

        # 同じ state でも expert が ja へ切り替わったら base の接頭辞には当たらない！
        r_ja_diff = eng_opt.predict(ja_on_base_state, task="ja")
        self.assertEqual(r_ja_diff["decision"]["expert"], "ja")
        self.assertFalse(r_ja_diff["cache"]["prefix_hit"])
        ref_ja_diff = eng_ref.predict(ja_on_base_state, task="ja")
        self.assertLessEqual(max(abs(a - b) for a, b in zip(ref_ja_diff["p"], r_ja_diff["p"])), 1e-6)

        # ja 連続 2 問 -> 2 問目は ja 接頭辞にヒットし、un-cached と一致する
        r_ja1 = eng_opt.predict(ja_row1)
        self.assertTrue(r_ja1["cache"]["prefix_saved"])
        r_ja2 = eng_opt.predict(ja_row2)
        self.assertTrue(r_ja2["cache"]["prefix_hit"])
        ref_ja2 = eng_ref.predict(ja_row2)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(ref_ja2["p"], r_ja2["p"])), 1e-6)

        # close() 後は全層が元の線形層に戻っている（LoRALinear が残っていない）
        eng_opt.close()
        self.assertNotIsInstance(st_opt.lm.model.layers[3].self_attn.o_proj, LoRALinear)


if __name__ == "__main__":
    unittest.main()
