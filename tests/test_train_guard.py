"""#19: 非有限（NaN / Inf）の検査と、最後の正常な保存を守る停止の CPU オフラインテスト。

- jevdistill/train_guard.py の単体テスト（フラグ・各検査・保存前の検査・記録）
- scripts/train_h2o_student.py の main() を、小さな偽の生徒（CPU の MLX）で実際に回す結合テスト。
  実モデル・GPU・runs/ data/ logs/ には触らない（ROOT を一時ディレクトリに差し替える）。
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
HAVE_MLX = importlib.util.find_spec("mlx") is not None


def load_train_mod():
    spec = importlib.util.spec_from_file_location("train_h2o_student_guard_test",
                                                  os.path.join(ROOT, "scripts", "train_h2o_student.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dir_hashes(d):
    out = {}
    for name in sorted(os.listdir(d)):
        with open(os.path.join(d, name), "rb") as f:
            out[name] = hashlib.sha256(f.read()).hexdigest()
    return out


class _MlxCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        cls.mx = mx
        cls._device = mx.default_device()
        mx.set_default_device(mx.cpu)  # 学習中の GPU を使わない

    @classmethod
    def tearDownClass(cls):
        cls.mx.set_default_device(cls._device)


@unittest.skipUnless(HAVE_MLX, "mlx が無い")
class GuardUnitTests(_MlxCpu):
    def setUp(self):
        from jevdistill import train_guard

        self.tg = train_guard
        self.tmp = tempfile.TemporaryDirectory()
        self.logs = []
        self.rec = os.path.join(self.tmp.name, "nonfinite_stop.json")
        self.guard = train_guard.NonFiniteGuard(log=lambda **kw: self.logs.append(kw), record_path=self.rec,
                                                last_saved={"ckpt": 7})

    def tearDown(self):
        self.tmp.cleanup()

    def _flag(self, tree):
        f = self.tg.finite_flag(tree)
        self.mx.eval(f)
        return bool(f.item())

    def test_finite_flag(self):
        mx = self.mx
        ok = {"a": mx.ones((3, 4)), "b": {"c": mx.zeros((2,), dtype=mx.float16)}, "step": mx.array(3, dtype=mx.uint64)}
        self.assertTrue(self._flag(ok))
        self.assertTrue(self._flag({}))
        for bad in (float("nan"), float("inf"), float("-inf")):
            for dt in (mx.float32, mx.float16, mx.bfloat16):
                t = mx.ones((5,), dtype=dt)
                t[2] = bad
                self.assertFalse(self._flag({"a": mx.ones((2,)), "x": [t]}), (bad, dt))
        # +inf と -inf が打ち消し合っても見逃さない
        t = mx.array([float("inf"), float("-inf")])
        self.assertFalse(self._flag([t]))
        # 整数（optimizer の step）は対象外
        self.assertTrue(self._flag({"step": mx.array([2 ** 40], dtype=mx.uint64)}))
        # 鍵の特定（記録用）
        t = mx.ones((3,))
        t[0] = float("nan")
        self.assertEqual(self.tg.nonfinite_keys({"ok": mx.ones((2,)), "bad": t}), ["bad"])

    def _expect_stop(self, where, fn):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(self.tg.NonFiniteStop) as cm:
                fn()
        self.assertEqual(cm.exception.code, self.tg.EXIT_NONFINITE)
        rec = cm.exception.record
        self.assertEqual(rec["where"], where)
        self.assertEqual(rec["last_saved"], {"ckpt": 7})
        saved = read_json(self.rec)
        self.assertEqual(saved["where"], where)
        self.assertEqual(self.logs[-1]["kind"], "nonfinite_stop")
        return rec

    def test_check_micro_loss_and_grad(self):
        mx = self.mx
        g_ok = mx.array(True)
        self.guard.begin_step(8)
        self.guard.check_micro(8, "teacher", {"id": "r0"}, 0.5, g_ok)  # 正常は何もしない
        self.assertFalse(os.path.exists(self.rec))
        rec = self._expect_stop("loss", lambda: self.guard.check_micro(8, "teacher", {"id": "r1"}, float("nan"), g_ok))
        self.assertEqual((rec["id"], rec["row_kind"]), ("r1", "teacher"))
        self.assertEqual([m["id"] for m in rec["micro"]], ["r0", "r1"])
        # 損失は有限、勾配だけ NaN（PR #20 の損失対策だけでは漏れる場合）
        g = {"lora_a": mx.array([1.0, float("nan")]), "lora_b": mx.ones((2,))}
        flag = self.guard.flag(g)
        mx.eval(flag)
        rec = self._expect_stop("grad", lambda: self.guard.check_micro(8, "image", {"id": "r2"}, 0.3, flag, g))
        self.assertEqual(rec["keys"], ["lora_a"])
        self.assertEqual(rec["loss"], 0.3)

    def test_check_batch(self):
        """短文バッチ（text_batch）の経路: 問いごとの損失と、バッチの勾配和を見る。"""
        mx = self.mx
        items = [("teacher", {"id": "b0"}), ("replay", {"id": "b1"})]
        self.guard.begin_step(11)
        self.guard.check_batch(11, items, [0.1, 0.2], {"w": mx.ones((2,))})
        rec = self._expect_stop("loss", lambda: self.guard.check_batch(11, items, [0.1, float("inf")], {"w": mx.ones((2,))}))
        self.assertEqual(rec["id"], "b1")
        g = {"w": mx.array([0.0, float("nan")])}
        rec = self._expect_stop("grad", lambda: self.guard.check_batch(12, items, [0.1, 0.2], g))
        self.assertEqual((rec["row_kind"], rec["ids"], rec["keys"]), ("text_batch", ["b0", "b1"], ["w"]))
        with self.assertRaises(ValueError):
            self.guard.check_batch(12, items, [0.1], g)

    def test_check_step(self):
        mx = self.mx
        self.assertAlmostEqual(self.guard.check_step(9, 1.25, mx.array(0.5)), 0.5)
        self._expect_stop("acc_loss", lambda: self.guard.check_step(9, float("inf"), mx.array(0.5)))
        self._expect_stop("grad_norm", lambda: self.guard.check_step(9, 1.0, mx.array(float("nan"))))
        self._expect_stop("grad_norm", lambda: self.guard.check_step(9, 1.0, mx.array(float("inf"))))

    def test_check_update_and_save_do_not_write(self):
        mx = self.mx
        params = {"w": mx.ones((3,))}
        state = {"w": {"m": mx.zeros((3,)), "v": mx.zeros((3,))}, "step": mx.array(1, dtype=mx.uint64)}
        self.guard.check_update(10, self.guard.flag(params, state))
        self.guard.check_save("ckpt", 10, params, state)  # 正常は通る
        bad_state = {"w": {"m": mx.zeros((3,)), "v": mx.array([0.0, float("nan"), 0.0])}}
        flag = self.guard.flag(params, bad_state)
        mx.eval(flag)
        rec = self._expect_stop("update", lambda: self.guard.check_update(10, flag, params, bad_state))
        self.assertEqual(rec["opt_keys"], ["w.v"])
        # 保存前: optimizer 状態が壊れていれば ckpt は止める。best / final は重みだけを見る
        self._expect_stop("save", lambda: self.guard.check_save("ckpt", 10, params, bad_state))
        self.guard.check_save("best", 10, params)
        bad_params = {"w": mx.array([1.0, float("inf"), 1.0])}
        for target in ("best", "final"):
            rec = self._expect_stop("save", lambda: self.guard.check_save(target, 10, bad_params))
            self.assertEqual(rec["target"], target)
            self.assertEqual(rec["param_keys"], ["w"])

    def test_record_failure_still_stops(self):
        g = self.tg.NonFiniteGuard(log=None, record_path=os.path.join(self.tmp.name, "no", "such", "\0bad"))
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(self.tg.NonFiniteStop):
                g.check_step(1, float("nan"), 0.0)


# ---------------------------------------------------------------- main() の結合テスト（偽の生徒）
if HAVE_MLX:
    import mlx.core as _mx
    import mlx.nn as _nn

    @_mx.custom_function
    def _nan_grad(x):
        return x

    @_nan_grad.vjp
    def _nan_grad_vjp(primals, cotangent, output):
        return cotangent * float("nan")

    class _TinyModel(_nn.Module):
        def __init__(self):
            super().__init__()
            self.head = _nn.Linear(4, 2)

        def __call__(self, x):
            return self.head(x)

    class FakeStudent:
        """train_h2o_student.py の main() が使う H2OStudent の口だけを持つ、CPU で動く小さな生徒。"""

        inject = None  # None / "grad" / "loss"
        inject_from_call = 0  # 学習中の label_logits の何回目から注入するか
        train_calls = 0

        def __init__(self, model_dir):
            self.model_dir = model_dir
            _mx.random.seed(0)
            self.model = _TinyModel()
            self.prompt = type("P", (), {"cfg": {"temperature": 1.0, "prompt": "fake"}})()
            self.max_pixels = 0
            self.load_seconds = 0.0
            self.lora_config = None
            self._vision_disk_cache = None
            self.configure_cache()

        def configure_cache(self, *a, **k):
            from jevdistill.feature_cache import FeatureCache

            self._vision_cache = FeatureCache(0, 0)

        def configure_disk_cache(self, *a, **k):
            pass

        def set_disk_cache_enabled(self, enabled):
            pass

        def _disk_cache_active(self):
            return False

        def should_grad_checkpoint(self, prep):
            return True

        def add_lora(self, rank=16, scale=2.0, dropout=0.0, keys=(), layers=None):
            self.lora_config = {"rank": rank, "scale": scale, "dropout": dropout, "keys": list(keys), "layers": None,
                                "n_modules": 1}
            return 1

        def trainable_count(self):
            from mlx.utils import tree_flatten

            return sum(v.size for _, v in tree_flatten(self.model.trainable_parameters()))

        def prepare(self, row):
            h = hashlib.sha256(row["id"].encode()).digest()
            x = [b / 255.0 - 0.5 for b in h[:4]]
            return {"n_tokens": 8, "ids": [1, 2, 3], "names": None, "label_key": None, "perm": [0, 1], "T": 1.0,
                    "x": _mx.array(x), "target": row.get("target"), "gold": row.get("gold"), "ref": row.get("ref")}

        def label_logits(self, prep, use_vision_cache=True):
            z = self.model(prep["x"])
            if self.model.training:
                cls = type(self)
                k = cls.train_calls
                cls.train_calls += 1
                if cls.inject and k >= cls.inject_from_call:
                    if cls.inject == "grad":
                        return _nan_grad(z)  # 損失は有限のまま、勾配だけ NaN
                    if cls.inject == "loss":
                        return z * float("nan")
            return z

        def predict(self, prep, use_vision_cache=False):
            p = _mx.softmax(self.label_logits(prep))
            return [float(v) for v in p.tolist()]

        def save_adapters(self, out_dir, extra=None):
            from mlx.utils import tree_flatten

            os.makedirs(out_dir, exist_ok=True)
            _mx.save_safetensors(os.path.join(out_dir, "adapters.safetensors"),
                                 dict(tree_flatten(self.model.trainable_parameters())))
            with open(os.path.join(out_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
                json.dump({"lora": self.lora_config, **(extra or {})}, f, indent=1)


@unittest.skipUnless(HAVE_MLX, "mlx が無い")
class TrainMainGuardTests(_MlxCpu):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        r = self.tmp.name
        os.makedirs(os.path.join(r, "models", "fake"))
        with open(os.path.join(r, "models", "fake", "w.safetensors"), "wb") as f:
            f.write(b"fake")
        rows = []
        for i in range(14):
            g = [1, 0] if i % 2 else [0, 1]
            rows.append({"id": f"r{i}", "source": "s", "type": "mc", "state": f"state {i}", "question": f"question {i}",
                         "options": ["A", "B"], "target": [0.7, 0.3] if i % 2 else [0.2, 0.8], "gold": g})
        with open(os.path.join(r, "train.jsonl"), "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
        with open(os.path.join(r, "licenses.json"), "w", encoding="utf-8") as f:
            json.dump({"sources": {"s": {"tier": "ok"}}}, f)
        FakeStudent.inject, FakeStudent.inject_from_call, FakeStudent.train_calls = None, 0, 0

    def tearDown(self):
        FakeStudent.inject = None
        self.tmp.cleanup()

    def run_main(self, name, steps, resume=False, extra=(), patches=()):
        r = self.tmp.name
        mod = load_train_mod()
        mod.ROOT = r  # runs/ logs/ を一時ディレクトリへ
        argv = ["train_h2o_student.py", "--name", name, "--steps", str(steps), "--model", os.path.join(r, "models", "fake"),
                "--train", os.path.join(r, "train.jsonl"), "--screens", "", "--screens-dev", "", "--screens-holdout", "",
                "--holdout", "", "--dev-ja", "", "--ja-eval", "", "--licenses", os.path.join(r, "licenses.json"),
                "--teacher-filter", "none", "--mix", "teacher=1", "--replay-n", "0", "--dev-text-n", "2",
                "--dev-image-pairs", "0", "--grad-accum", "2", "--warmup", "1", "--eval-every", "2", "--save-every", "1",
                "--max-footprint-gb", "1000", *extra]
        if resume:
            argv.append("--resume")
        FakeStudent.train_calls = 0
        code = 0
        with contextlib.ExitStack() as es:
            es.enter_context(mock.patch("jevdistill.h2o_student.H2OStudent", FakeStudent))
            es.enter_context(mock.patch.object(sys, "argv", argv))
            es.enter_context(contextlib.redirect_stdout(io.StringIO()))
            es.enter_context(contextlib.redirect_stderr(io.StringIO()))
            for p in patches:
                es.enter_context(p)
            try:
                mod.main()
            except SystemExit as e:
                code = e.code
        return code, os.path.join(r, "runs", "h2o-student", name)

    def logs(self, name):
        p = os.path.join(self.tmp.name, "logs", f"h2o-{name}.jsonl")
        with open(p, encoding="utf-8") as f:
            return [json.loads(l) for l in f]

    def test_normal_run_and_guard_does_not_change_numerics(self):
        code, out = self.run_main("n1", 4)
        self.assertEqual(code, 0)
        self.assertEqual(read_json(os.path.join(out, "ckpt", "progress.json"))["step"], 4)
        self.assertTrue(os.path.exists(os.path.join(out, "final", "adapters.safetensors")))
        self.assertFalse(os.path.exists(os.path.join(out, "nonfinite_stop.json")))
        self.assertFalse([l for l in self.logs("n1") if l["kind"] == "nonfinite_stop"])
        # 検査を何もしないものに差し替えても、重みと optimizer 状態はビット単位で同じ（学習の数値を変えない）
        from jevdistill import train_guard

        class Noop(train_guard.NonFiniteGuard):
            def check_micro(self, *a, **k):
                pass

            def check_step(self, *a, **k):
                return 0.0

            def check_update(self, *a, **k):
                pass

            def check_save(self, *a, **k):
                pass

        code, out2 = self.run_main("n2", 4, patches=[mock.patch("jevdistill.train_guard.NonFiniteGuard", Noop)])
        self.assertEqual(code, 0)
        for sub in ("ckpt", "final"):
            for f in ("adapters.safetensors",) + (("optimizer.safetensors",) if sub == "ckpt" else ()):
                self.assertEqual(read_bytes(os.path.join(out, sub, f)), read_bytes(os.path.join(out2, sub, f)), (sub, f))

    def _stop_keeps_ckpt(self, inject, where):
        code, out = self.run_main("s", 3)
        self.assertEqual(code, 0)
        ckpt = os.path.join(out, "ckpt")
        before = dir_hashes(ckpt)
        final_before = dir_hashes(os.path.join(out, "final"))
        # 再開して step 4 の最初の問いから注入する
        FakeStudent.inject, FakeStudent.inject_from_call = inject, 0
        code, _ = self.run_main("s", 6, resume=True)
        FakeStudent.inject = None
        self.assertEqual(code, 4)
        self.assertEqual(dir_hashes(ckpt), before)  # 最後の正常な保存はバイト単位で同じ
        self.assertEqual(read_json(os.path.join(ckpt, "progress.json"))["step"], 3)
        self.assertEqual(dir_hashes(os.path.join(out, "final")), final_before)  # final も書かれない
        self.assertFalse(os.path.exists(os.path.join(out, "best")))
        rec = read_json(os.path.join(out, "nonfinite_stop.json"))
        self.assertEqual((rec["step"], rec["where"], rec["last_saved"]), (4, where, {"ckpt": 3}))
        stops = [l for l in self.logs("s") if l["kind"] == "nonfinite_stop"]
        self.assertEqual(len(stops), 1)
        self.assertFalse([l for l in self.logs("s") if l["kind"] == "step" and l["step"] >= 4])
        # 原因を取り除けば、残っていた ckpt からそのまま再開して最後まで進む（再開互換）
        code, _ = self.run_main("s", 6, resume=True)
        self.assertEqual(code, 0)
        self.assertEqual(read_json(os.path.join(ckpt, "progress.json"))["step"], 6)

    def test_grad_only_nan_stops_before_update_and_keeps_ckpt(self):
        self._stop_keeps_ckpt("grad", "grad")

    def test_nan_loss_stops_and_keeps_ckpt(self):
        self._stop_keeps_ckpt("loss", "loss")

    def test_nonfinite_after_update_is_not_saved(self):
        import mlx.optimizers as optim

        code, out = self.run_main("u", 2)
        self.assertEqual(code, 0)
        ckpt = os.path.join(out, "ckpt")
        before = dir_hashes(ckpt)

        class BadAdamW(optim.AdamW):
            """勾配は有限でも、更新で optimizer 状態と重みが壊れる場合を作る。"""

            def apply_single(self, gradient, parameter, state):
                out_ = super().apply_single(gradient, parameter, state)
                state["v"] = state["v"] * float("inf")
                return out_ * float("nan")

        code, _ = self.run_main("u", 4, resume=True, patches=[mock.patch("mlx.optimizers.AdamW", BadAdamW)])
        self.assertEqual(code, 4)
        self.assertEqual(dir_hashes(ckpt), before)
        rec = read_json(os.path.join(out, "nonfinite_stop.json"))
        self.assertEqual((rec["step"], rec["where"]), (3, "update"))
        self.assertTrue(rec["param_keys"])
        self.assertTrue(rec["opt_keys"])

    def test_script_checks_before_update(self):
        """学習ループで、更新の前に検査があり、旧来の『更新後に ckpt を step-1 で上書き』が無いこと。"""
        with open(os.path.join(ROOT, "scripts", "train_h2o_student.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn('save("ckpt", step - 1)', src)
        i_upd = src.index("opt.update(st.model, grads)")
        self.assertLess(src.index("guard.check_step("), i_upd)
        self.assertLess(src.index("guard.check_micro("), i_upd)
        self.assertGreater(src.index("guard.check_update("), i_upd)
        body = src[src.index("    def save(dirname, step"):]
        self.assertLess(body.index("guard.check_save("), body.index("st.save_adapters("))


if __name__ == "__main__":
    unittest.main()
