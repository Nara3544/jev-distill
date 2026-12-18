"""expert_router の CPU テスト。モデル・実重み・ネットワークは使わない（MLX の小さな偽モデルの試験は MLX があるときだけ）。"""
import ast
import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest

from jevdistill import expert_router as er

ROOT = Path(__file__).resolve().parents[1]
HAS_MLX = importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("mlx_vlm") is not None


def write_st(path, tensors):
    """純 Python で safetensors を書く。tensors: name -> (shape, 値)。"""
    header, blobs, off = {}, [], 0
    for name, (shape, val) in tensors.items():
        n = math.prod(shape)
        b = struct.pack(f"<{n}f", *([float(val)] * n))
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def make_base(tmp):
    d = Path(tmp) / "base-model"
    d.mkdir()
    (d / ".h2o_revision").write_text("rev-test\n")
    (d / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 4}}))
    return er.base_identity(str(d))


def make_adapter(tmp, name, base, val=0.1, rank=2, layers=(0, 1), keys=("self_attn.q_proj",), dim=4,
                 extra_tensor=False, n_modules=None, revision=None):
    d = Path(tmp) / name
    d.mkdir()
    tensors = {}
    for i in layers:
        for k in keys:
            p = f"language_model.model.layers.{i}.{k}."
            tensors[p + "lora_a"] = ((dim, rank), val)
            tensors[p + "lora_b"] = ((rank, dim), val)
    if extra_tensor:
        tensors["language_model.model.embed_tokens.weight"] = ((2, 2), 1.0)
    write_st(d / er.ADAPTER_FILE, tensors)
    cfg = {"base_model_dir": base["base_model_dir"], "base_revision": revision or base["base_revision"],
           "lora": {"rank": rank, "scale": 2.0, "dropout": 0.0, "keys": list(keys), "layers": list(layers),
                    "n_modules": n_modules or len(layers) * len(keys)}}
    (d / er.CONFIG_FILE).write_text(json.dumps(cfg))
    return str(d)


def cand(adapter_dir, expert="image", **kw):
    c = {"schema_version": 1, "expert": expert, "adapter_dir": adapter_dir,
         "adapter_sha256": er.sha256_file(os.path.join(adapter_dir, er.ADAPTER_FILE)), "status": "candidate"}
    c.update(kw)
    return c


class FakeBackend(er.Backend):
    def __init__(self, ident):
        self.ident = ident
        self.applied = None
        self.training = False
        self.fail_apply = self.fail_restore = False
        self.delay = 0.0
        self.inside = self.max_inside = 0
        self.loads = []
        self.released = []

    def identity(self):
        return self.ident

    def check_inference(self):
        if self.training:
            raise RuntimeError("training")

    def prepare(self, row):
        return row

    def predict(self, prep, use_vision_cache=False):
        self.inside += 1
        self.max_inside = max(self.max_inside, self.inside)
        time.sleep(self.delay)
        out = self.applied["sha"] if self.applied else "base"
        self.inside -= 1
        return out

    def load(self, adapter_path, cfg):
        h = {"sha": er.sha256_file(adapter_path)}
        self.loads.append(h["sha"])
        return h

    def apply(self, handle):
        if handle is None and self.fail_restore:
            raise RuntimeError("restore failed")
        if handle is not None and self.fail_apply:
            self.applied = {"sha": "half"}
            raise RuntimeError("apply failed")
        self.applied = handle

    def is_base(self):
        return self.applied is None

    def release(self, handle):
        self.released.append(handle["sha"])


IMG = {"images": ["x.png"], "state": "業務アプリのスクリーンショット。", "q": {"type": "noul",
       "instructions": "画面を見て答える: 変更は保存されたか", "criteria": {"true": "保存は成功した", "false": "失敗した"}}}
JA = {"state": "受信メール（経理部）: 領収書が1枚足りません。金曜までに再提出をお願いします。",
      "question": "このメールに対して自分が何か対応する必要があるか", "options": ["true", "false"]}
OP = {"state": "設定画面が開いている。", "question": "次にクリックすべき項目はどれか", "options": ["保存", "取消"]}
EN = {"state": "The invoice total matches the payment.", "question": "Is the record consistent?", "options": ["yes", "no"]}
ZH = {"state": "患者出现发热和咳嗽症状。", "question": "最可能的诊断是什么", "options": ["肺炎", "感冒"]}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.base = make_base(self.tmp)
        self.reg = er.Registry(os.path.join(self.tmp, "state"))
        self.reg.init(self.base)

    def add(self, name, expert, approve=True, **kw):
        d = make_adapter(self.tmp, name, self.base, **kw)
        e, _ = self.reg.submit(cand(d, expert))
        if approve:
            self.reg.approve(e["id"], "tester", e["adapter_sha256"])
        return e


class TestCandidate(Base):
    def test_keys_match_h2o_student(self):
        tree = ast.parse((ROOT / "jevdistill" / "h2o_student.py").read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "LORA_KEYS_DEFAULT":
                self.assertEqual(tuple(ast.literal_eval(node.value)), er.ALLOWED_LORA_KEYS)
                return
        self.fail("LORA_KEYS_DEFAULT not found")

    def test_schema_strict(self):
        d = make_adapter(self.tmp, "a", self.base)
        good = cand(d)
        er.validate_candidate(good)
        bad = [dict(good, extra=1), dict(good, status="approved"), dict(good, schema_version=2),
               dict(good, schema_version=True), dict(good, expert="code"), dict(good, adapter_dir="rel/a"),
               dict(good, adapter_dir=d + "/../a"), dict(good, adapter_sha256=good["adapter_sha256"].upper()),
               dict(good, adapter_sha256="0" * 63)]
        missing = dict(good)
        del missing["status"]
        for b in bad + [missing, [good]]:
            with self.assertRaises(er.RouterError, msg=b):
                er.validate_candidate(b)

    def test_submit_is_not_activation(self):
        e = self.add("a", "image", approve=False)
        self.assertEqual(e["status"], "candidate")
        snap = self.reg.snapshot()
        self.assertIsNone(snap["experts"]["image"]["active"])
        self.assertEqual(er.select(IMG, snap).reason, "unregistered:image")
        again, new = self.reg.submit(cand(e["source_dir"]))
        self.assertFalse(new)
        self.assertEqual(again["id"], e["id"])

    def test_submit_rejections(self):
        d = make_adapter(self.tmp, "a", self.base)
        with self.assertRaisesRegex(er.AdapterError, "sha256"):
            self.reg.submit(cand(d, adapter_sha256="0" * 64))
        cases = [("rev", dict(revision="other"), "版"), ("extra", dict(extra_tensor=True), "LoRA 以外"),
                 ("nmod", dict(n_modules=5), "層の数"), ("deep", dict(layers=(7,)), "層数"),
                 ("key", dict(keys=("lm_head",)), "未知")]
        for name, kw, msg in cases:
            d = make_adapter(self.tmp, name, self.base, **kw)
            with self.assertRaisesRegex(er.AdapterError, msg):
                self.reg.submit(cand(d))
        d = Path(self.tmp) / "link"
        d.mkdir()
        src = make_adapter(self.tmp, "real", self.base)
        os.symlink(os.path.join(src, er.ADAPTER_FILE), d / er.ADAPTER_FILE)
        (d / er.CONFIG_FILE).write_bytes(Path(src, er.CONFIG_FILE).read_bytes())
        with self.assertRaisesRegex(er.AdapterError, "通常のファイル"):
            self.reg.submit(cand(str(d), adapter_sha256=er.sha256_file(os.path.join(src, er.ADAPTER_FILE))))
        self.assertEqual(self.reg.snapshot()["entries"], {})
        self.assertEqual([p for p in os.listdir(self.reg.store_dir) if p.startswith(".incoming")], [])

    def test_bad_header(self):
        d = make_adapter(self.tmp, "a", self.base)
        p = Path(d) / er.ADAPTER_FILE
        raw = bytearray(p.read_bytes())
        p.write_bytes(raw[:-4])  # 末尾を欠く
        with self.assertRaisesRegex(er.AdapterError, "位置"):
            er.read_safetensors_header(str(p))
        p.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
        with self.assertRaisesRegex(er.AdapterError, "長さ"):
            er.read_safetensors_header(str(p))


class TestApproval(Base):
    def test_approve_needs_exact_hash_and_name(self):
        e = self.add("a", "ja", approve=False)
        with self.assertRaises(er.RouterError):
            self.reg.approve(e["id"], "tester", e["adapter_sha256"][:12])
        with self.assertRaises(er.RouterError):
            self.reg.approve(e["id"], " ", e["adapter_sha256"])
        self.reg.approve(e["id"], "tester", e["adapter_sha256"])
        with self.assertRaises(er.RouterError):
            self.reg.approve(e["id"], "tester", e["adapter_sha256"])
        d = er.select(JA, self.reg.snapshot())
        self.assertEqual((d.expert, d.entry_id), ("ja", e["id"]))

    def test_source_change_after_submit_is_ignored(self):
        e = self.add("a", "ja", approve=False)
        Path(e["source_dir"], er.ADAPTER_FILE).write_bytes(b"changed")
        self.reg.approve(e["id"], "tester", e["adapter_sha256"])  # 保管庫の写しを検証する

    def test_tampered_store(self):
        e = self.add("a", "ja", approve=False)
        apath, _ = self.reg.entry_paths(e)
        raw = bytearray(Path(apath).read_bytes())
        raw[-1] ^= 1
        Path(apath).write_bytes(raw)
        with self.assertRaisesRegex(er.AdapterError, "改ざん"):
            self.reg.approve(e["id"], "tester", e["adapter_sha256"])
        self.assertIn("NG", self.reg.verify_all()[e["id"]])

    def test_reject(self):
        e = self.add("a", "image", approve=False)
        self.reg.reject(e["id"], "tester", "精度不足")
        with self.assertRaises(er.RouterError):
            self.reg.approve(e["id"], "tester", e["adapter_sha256"])

    def test_history_and_rollback(self):
        e1 = self.add("v1", "image", val=0.1)
        e2 = self.add("v2", "image", val=0.2)
        e3 = self.add("v3", "image", val=0.3)
        act = lambda: self.reg.snapshot()["experts"]["image"]["active"]  # noqa: E731
        self.assertEqual(act(), e3["id"])
        self.reg.rollback("image", "tester")
        self.assertEqual(act(), e2["id"])
        self.reg.rollback("image", "tester", to=e3["id"])
        self.assertEqual(act(), e3["id"])
        self.reg.deactivate("image", "tester")
        self.assertIsNone(act())
        self.assertEqual(er.select(IMG, self.reg.snapshot()).expert, er.BASE)
        self.reg.rollback("image", "tester")
        self.assertEqual(act(), e3["id"])
        self.reg.rollback("image", "tester")
        self.assertEqual(act(), e1["id"])
        with self.assertRaises(er.RouterError):
            self.reg.rollback("image", "tester")
        events = [ev["event"] for ev in self.reg.history(expert="image")]
        self.assertEqual(events, ["submit", "approve"] * 3 + ["rollback", "rollback", "deactivate", "rollback", "rollback"])
        gens = [ev["generation"] for ev in self.reg.history()]
        self.assertEqual(gens, sorted(gens))
        self.assertEqual(gens[-1], self.reg.snapshot()["generation"])

    def test_rollback_target_verified(self):
        e1 = self.add("v1", "image", val=0.1)
        self.add("v2", "image", val=0.2)
        apath, _ = self.reg.entry_paths(e1)
        Path(apath).write_bytes(Path(apath).read_bytes()[:-1] + b"\x00")
        with self.assertRaises(er.AdapterError):
            self.reg.rollback("image", "tester")
        self.assertNotEqual(self.reg.snapshot()["experts"]["image"]["active"], e1["id"])

    def test_concurrent_submit(self):
        dirs = [make_adapter(self.tmp, f"c{i}", self.base, val=i / 10) for i in range(8)]
        errs = []

        def go(d):
            try:
                self.reg.submit(cand(d, "operation"))
            except Exception as e:  # pragma: no cover
                errs.append(e)
        ts = [threading.Thread(target=go, args=(d,)) for d in dirs]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(errs, [])
        self.assertEqual(len(self.reg.snapshot()["entries"]), 8)
        self.assertEqual(len(self.reg.history()), 9)  # init + 8

    def test_other_base(self):
        with self.assertRaises(er.RouterError):
            self.reg.init(dict(self.base, base_revision="other"))


class TestSelect(Base):
    def setUp(self):
        super().setUp()
        for n, ex in enumerate(er.EXPERTS):
            self.add(ex, ex, val=0.1 * (n + 1))
        self.snap = self.reg.snapshot()

    def test_auto(self):
        got = {k: er.select(r, self.snap) for k, r in dict(img=IMG, ja=JA, op=OP, en=EN, zh=ZH).items()}
        self.assertEqual({k: d.expert for k, d in got.items()},
                         dict(img="image", ja="ja", op="operation", en="base", zh="base"))
        amb = dict(IMG, q=dict(IMG["q"], instructions="次に押すべきボタンはどれか"))
        self.assertEqual(er.select(amb, self.snap).reason, "ambiguous:image+operation")
        self.assertEqual(er.select({}, self.snap).reason, "no_match:empty")
        self.assertEqual(er.select({"question": "Which button should I click next?"}, self.snap).expert, "operation")
        # 状況文の「入力してください」や一般語の press / 操作 では操作扱いにしない
        phish = dict(JA, state="下記のサイトにログインし、暗証番号を入力してください。", question="これは詐欺メールか")
        self.assertEqual(er.select(phish, self.snap).expert, "ja")
        for q in ("Mice can learn to press a lever to get food. Why?", "遺伝子操作の倫理的な問題はどれか"):
            self.assertNotEqual(er.select({"question": q}, self.snap).expert, "operation", q)
        self.assertEqual(er.select(amb, self.snap, prefer=("operation",)).expert, "operation")
        self.assertEqual(er.select(amb, self.snap, prefer=("image", "operation")).expert, "image")
        self.assertEqual(er.select(amb, self.snap, prefer=("ja",)).expert, er.BASE)

    def test_explicit(self):
        self.assertEqual(er.select(EN, self.snap, task="ja").expert, "ja")
        self.assertEqual(er.select(IMG, self.snap, task="base").expert, er.BASE)
        self.assertEqual(er.select(IMG, self.snap, task="code").reason, "unregistered:code")
        self.assertEqual(er.select(JA, self.snap, task="image").reason, "incompatible:image_expert_needs_image")
        amb = dict(IMG, question="どこをクリックするか")
        self.assertEqual(er.select(amb, self.snap, task="operation").expert, "operation")

    def test_labels_do_not_route(self):
        """正解・教師・評価タグ・出典などを変えても選択は変わらない。"""
        noise = [{"gold": [1.0, 0.0]}, {"gold": [0.0, 1.0]}, {"target": [0.3, 0.7]}, {"ref": [0.5, 0.5]},
                 {"tag": "画像"}, {"tag": "operation"}, {"source": "screens-v3"}, {"family": "ui32:payment"},
                 {"template": "click_button"}, {"id": "op-001"}, {"split": "eval"}, {"values": [1, 2]},
                 {"type": "choice"}, {"ui32": {"correct_side": "left"}}, {"expert": "operation"}, {"task": "image"}]
        for row in (IMG, JA, OP, EN, ZH):
            want = er.select(row, self.snap).to_dict()
            for n in noise:
                self.assertEqual(er.select({**row, **n}, self.snap).to_dict(), want, n)


class TestRouter(Base):
    def setUp(self):
        super().setUp()
        self.e = {ex: self.add(ex, ex, val=0.1 * (n + 1)) for n, ex in enumerate(er.EXPERTS)}
        self.be = FakeBackend(self.base)
        self.router = er.ExpertRouter(self.be, self.reg)

    def test_routes_one_expert(self):
        for row, ex in ((IMG, "image"), (JA, "ja"), (OP, "operation"), (EN, None), (IMG, "image"), (EN, None)):
            out, d = self.router.predict(row)
            self.assertEqual(out, self.e[ex]["adapter_sha256"] if ex else "base")
            self.assertEqual(d.expert, ex or er.BASE)
        self.assertEqual(len(self.be.loads), 3)
        self.router.restore()
        self.assertTrue(self.be.is_base())
        self.assertEqual(self.router.resident_bytes, 0)

    def test_base_mismatch(self):
        with self.assertRaises(er.AdapterError):
            er.ExpertRouter(FakeBackend(dict(self.base, base_revision="x")), self.reg)

    def test_training_refused(self):
        self.be.training = True
        with self.assertRaises(RuntimeError):
            self.router.predict(IMG)

    def test_failed_apply_restores_base(self):
        self.be.fail_apply = True
        with self.assertRaises(RuntimeError):
            self.router.predict(IMG)
        self.assertTrue(self.be.is_base())
        self.be.fail_apply = False
        self.assertEqual(self.router.predict(IMG)[0], self.e["image"]["adapter_sha256"])

    def test_broken_when_restore_fails(self):
        self.be.fail_apply = self.be.fail_restore = True
        with self.assertRaises(er.RouterBroken):
            self.router.predict(IMG)
        self.be.fail_apply = self.be.fail_restore = False
        with self.assertRaises(er.RouterBroken):
            self.router.predict(EN)

    def test_tampered_falls_back_to_base(self):
        apath, _ = self.reg.entry_paths(self.e["ja"])
        Path(apath).write_bytes(Path(apath).read_bytes()[:-1] + b"\x01")
        out, d = self.router.predict(JA)
        self.assertEqual(out, "base")
        self.assertTrue(d.reason.startswith("load_failed:ja"), d.reason)
        self.assertEqual(self.router.stats["fallbacks"], 1)

    def test_memory_limit(self):
        nbytes = self.e["image"]["tensor_bytes"]
        r = er.ExpertRouter(self.be, self.reg, max_resident_bytes=nbytes * 2)
        for row in (IMG, JA, OP, IMG):
            r.predict(row)
            self.assertLessEqual(r.resident_bytes, nbytes * 2)
        self.assertEqual(r.stats["evictions"], 2)
        small = er.ExpertRouter(FakeBackend(self.base), self.reg, max_resident_bytes=nbytes - 1)
        out, d = small.predict(IMG)
        self.assertEqual((out, d.expert), ("base", er.BASE))
        self.assertIn("メモリ上限", d.reason)
        one = er.ExpertRouter(FakeBackend(self.base), self.reg, max_resident=1)
        for row in (IMG, JA):
            one.predict(row)
        self.assertEqual(len(one._loaded), 1)

    def test_registry_change_applies_next_request(self):
        self.router.predict(JA)
        self.reg.deactivate("ja", "tester")
        out, d = self.router.predict(JA)
        self.assertEqual((out, d.reason), ("base", "unregistered:ja"))
        self.assertIn(self.e["ja"]["adapter_sha256"], self.be.released)
        self.reg.rollback("ja", "tester")
        self.assertEqual(self.router.predict(JA)[0], self.e["ja"]["adapter_sha256"])

    def test_concurrent(self):
        self.be.delay = 0.002
        self.router = er.ExpertRouter(self.be, self.reg, max_pending=64)
        rows = [IMG, JA, OP, EN] * 10
        results, errs = [], []

        def go(row):
            try:
                results.append((row is EN, *self.router.predict(row)))
            except Exception as e:  # pragma: no cover
                errs.append(e)
        ts = [threading.Thread(target=go, args=(r,)) for r in rows]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(errs, [])
        self.assertEqual(len(results), len(rows))
        self.assertEqual(self.be.max_inside, 1)
        for is_base, out, d in results:
            self.assertEqual(out, "base" if is_base else d.adapter_sha256)

    def test_busy(self):
        r = er.ExpertRouter(self.be, self.reg, max_pending=1)
        gate, started = threading.Event(), threading.Event()
        orig = self.be.predict

        def slow(prep, use_vision_cache=False):
            started.set()
            gate.wait(5)
            return orig(prep)
        self.be.predict = slow
        t = threading.Thread(target=r.predict, args=(IMG,))
        t.start()
        started.wait(5)
        with self.assertRaises(er.RouterBusy):
            r.predict(JA)
        gate.set()
        t.join()
        self.assertEqual(r.stats["busy"], 1)


class TestCli(Base):
    def run_cli(self, *argv):
        spec = importlib.util.spec_from_file_location("expert_router_cli", ROOT / "scripts" / "expert_router.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = mod.main(["--state-dir", self.reg.state_dir, *argv])
        return code, out.getvalue(), err.getvalue()

    def test_flow(self):
        d = make_adapter(self.tmp, "a", self.base)
        cp = Path(self.tmp) / "cand.json"
        cp.write_text(json.dumps(cand(d, "operation")))
        code, out, _ = self.run_cli("submit", str(cp))
        self.assertEqual(code, 0)
        e = json.loads(out)["entry"]
        rows = Path(self.tmp) / "rows.jsonl"
        rows.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in (OP, {"task": "base", "row": OP})))
        code, out, _ = self.run_cli("route", "--input", str(rows))
        self.assertEqual([json.loads(l)["reason"] for l in out.splitlines()], ["unregistered:operation", "explicit:base"])
        code, _, err = self.run_cli("approve", e["id"], "--approver", "me", "--confirm-sha256", "0" * 64)
        self.assertEqual(code, 1)
        self.assertIn("一致しません", err)
        code, _, _ = self.run_cli("approve", e["id"], "--approver", "me", "--confirm-sha256", e["adapter_sha256"])
        self.assertEqual(code, 0)
        code, out, _ = self.run_cli("route", "--input", str(rows))
        self.assertEqual(json.loads(out.splitlines()[0])["expert"], "operation")
        self.assertEqual(self.run_cli("verify")[0], 0)
        code, out, _ = self.run_cli("history", "--expert", "operation")
        self.assertEqual([json.loads(l)["event"] for l in out.splitlines()], ["submit", "approve"])
        self.assertEqual(self.run_cli("deactivate", "operation", "--approver", "me")[0], 0)
        self.assertEqual(self.run_cli("rollback", "operation", "--approver", "me")[0], 0)
        self.assertEqual(self.run_cli("predict", "--input", str(rows))[0], 2)  # --load-model 無しでは読まない


@unittest.skipUnless(HAS_MLX, "MLX / mlx_vlm が無い")
class TestMLXBackend(Base):
    """数値の偽モデル（4x4 の線形層 2 つ）を CPU で動かし、LoRA の掛け外しと元への復元を確かめる。"""

    def test_apply_and_restore(self):
        import mlx.core as mx
        import mlx.nn as nn
        from types import SimpleNamespace as NS
        mx.set_default_device(mx.cpu)
        mx.random.seed(0)
        blocks = [NS(self_attn=NS(q_proj=nn.Linear(4, 4, bias=False))) for _ in range(2)]
        x = mx.random.normal((1, 4))

        def fwd(prep, use_vision_cache=False):
            h = prep
            for b in blocks:
                h = b.self_attn.q_proj(h)
            return h.tolist()
        student = NS(lora_config=None, lm=NS(model=NS(layers=blocks)), model=NS(training=False),
                     model_dir=str(Path(self.tmp) / "base-model"), prepare=lambda row: x, predict=fwd)
        ref = fwd(x)
        shas = {}
        for name, val in (("ja", 0.05), ("operation", 0.2)):
            d = Path(self.tmp) / name
            d.mkdir()
            w = {}
            for i in (0, 1):
                p = f"language_model.model.layers.{i}.self_attn.q_proj."
                w[p + "lora_a"] = mx.full((4, 2), val)
                w[p + "lora_b"] = mx.full((2, 4), val)
            mx.save_safetensors(str(d / er.ADAPTER_FILE), w)
            (d / er.CONFIG_FILE).write_text(json.dumps({
                "base_model_dir": self.base["base_model_dir"], "base_revision": self.base["base_revision"],
                "lora": {"rank": 2, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj"], "layers": [0, 1],
                         "n_modules": 2}}))
            e, _ = self.reg.submit(cand(str(d), name))
            self.reg.approve(e["id"], "tester", e["adapter_sha256"])
            shas[name] = e
        be = er.MLXBackend(student)
        router = er.ExpertRouter(be, self.reg)
        outs = {}
        for row, ex in ((JA, "ja"), (OP, "operation"), (EN, "base"), (JA, "ja")):
            out, d = router.predict(row)
            self.assertEqual(d.expert, ex)
            outs.setdefault(ex, []).append(out)
        self.assertEqual(outs["base"][0], ref)
        self.assertNotEqual(outs["ja"][0], ref)
        self.assertNotEqual(outs["ja"][0], outs["operation"][0])
        self.assertEqual(outs["ja"][0], outs["ja"][1])
        router.restore()
        self.assertTrue(be.is_base())
        self.assertEqual(fwd(x), ref)
        student.lora_config = {"rank": 2}
        with self.assertRaises(er.AdapterError):
            er.MLXBackend(student)


if __name__ == "__main__":
    unittest.main()
