"""専門 LoRA の自動改善サイクル（jevdistill/improvement_cycle.py）の模擬一巡テスト。オフライン・CPU だけ。一時フォルダにだけ書く。

    .venv-h2o/bin/python -m unittest tests/test_improvement_cycle.py

モデル・GPU・学習は使わない。基盤は一時フォルダの小さな偽物、予測は決定則の模擬の生徒（pred_provenance.predict_to_file を
通し、出どころの記録も本物と同じ経路で書く）、学習は偽の runner（正しい形の小さな safetensors と設定を書くだけ）で置き換える。
"""
import contextlib
import hashlib
import math
import struct
from unittest import mock
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import expert_router as er  # noqa: E402
from jevdistill import improvement_cycle as ic  # noqa: E402
from jevdistill import pred_provenance as prov  # noqa: E402
from jevdistill import synth_core as core  # noqa: E402

HAVE_PIL = importlib.util.find_spec("PIL") is not None
HAVE_FONTS = all(os.path.exists(os.path.join("/System/Library/Fonts", f)) for f in core.FONTS_TRAIN + core.FONTS_HELDOUT)


def rj(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rtext(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def wtext(path, s):
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)


def wj(path, obj):
    wtext(path, json.dumps(obj, ensure_ascii=False))


def events_of(c):
    return [json.loads(ln)["event"] for ln in rtext(c.audit_path).splitlines() if ln.strip()]


def build_dataset(tmp, domains=("ja_business", "deadline", "safety"), rows=None, eval_pairs=2, dev_pairs=3, seed=7):
    rows = rows or {d: 24 for d in domains}
    core.load_templates(list(domains))
    plan = core.plan_pairs(list(domains), rows, eval_pairs, dev_pairs, None)
    out = os.path.join(tmp, "ds")
    by, _man, _ = core.build_dataset(out, plan, seed)
    return out, by


def make_base_model(tmp):
    d = os.path.join(tmp, "base-model")
    os.makedirs(d)
    wtext(os.path.join(d, ".h2o_revision"), "rev-test\n")
    wj(os.path.join(d, "config.json"), {"text_config": {"num_hidden_layers": 4}})
    wj(os.path.join(d, "serve_config.json"), {"temperature": 1.0})
    wtext(os.path.join(d, "model.safetensors"), "fake weights")
    return d


def first(conf=0.9):
    return lambda row: (0, conf)


def gold(conf=0.9):
    return lambda row: (row["gold"].index(1.0), conf)


def wrong_on(ids, conf=0.9):
    """ids の行だけ外し、ほかは当てる。"""
    ids = set(ids)
    return lambda row: ((row["gold"].index(1.0) + (row["id"] in ids)) % len(row["gold"]), conf)


class MockStudent:
    """決定則で答える模擬の生徒。rule(row) → (選ぶ位置, 確率)。"""

    def __init__(self, model_dir, rule, too_long=()):
        self.model_dir, self.rule, self.too_long = model_dir, rule, set(too_long)
        self.prompt = type("P", (), {"cfg": dict(rj(os.path.join(model_dir, "serve_config.json")), _config_dir=model_dir)})()
        self.label_ids = {"A": 1, "B": 2}
        self.min_pixels, self.max_pixels = 1, 2

    def prepare(self, row):
        n = len(row["gold"])
        return {"row": row, "perm": list(range(n)), "n_tokens": 10 ** 6 if row["id"] in self.too_long else 10,
                "names": [str(i) for i in range(n)], "label_key": tuple(range(n)),
                "ids": list(hashlib.sha256(prov.canon(row)).digest())}

    def predict(self, prep):
        k, conf = self.rule(prep["row"])
        n = len(prep["perm"])
        return [conf if i == k else (1.0 - conf) / (n - 1) for i in range(n)]


class RealLookingStudent(MockStudent):
    """本物のサイクルの経路を試すため、記録の上で本物の H2OStudent と同じ型名になる模擬。"""


RealLookingStudent.__module__, RealLookingStudent.__qualname__ = "jevdistill.h2o_student", "H2OStudent"


def resign(path, change):
    """出どころの記録を書き換え、指紋も作り直す（形や中身の検査を、指紋の検査とは別に試すため）。"""
    mp = prov.prov_path(path)
    man = rj(mp)
    change(man)
    man.pop("manifest_sha256", None)
    man["manifest_sha256"] = prov.sha_bytes(prov.canon(man))
    wj(mp, man)
    return path


def write_adapter(d, cfg_extra, base_dir, revision="rev-test", val=0.1):
    """expert_router が受け取れる小さな LoRA（2 層・rank 2）。val で中身（sha256）を変える。"""
    os.makedirs(d, exist_ok=True)
    header, blob = {}, b""
    for i in (0, 1):
        for part, shape in (("lora_a", [4, 2]), ("lora_b", [2, 4])):
            b = struct.pack("<8f", *([val] * 8))
            header[f"language_model.model.layers.{i}.self_attn.q_proj.{part}"] = {
                "dtype": "F32", "shape": shape, "data_offsets": [len(blob), len(blob) + len(b)]}
            blob += b
    h = json.dumps(header).encode()
    with open(os.path.join(d, "adapters.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + blob)
    wj(os.path.join(d, "adapter_config.json"), dict({
        "base_model_dir": os.path.relpath(base_dir, ROOT), "base_revision": revision,
        "lora": {"rank": 2, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj"], "layers": [0, 1], "n_modules": 2}},
        **cfg_extra))
    return d


def fake_runner_factory(runs_root, mutate=None, revision="rev-test"):
    def runner(argv, cwd, env, log):
        a = ic._argv_dict(argv)
        rc = {"name": a["--name"], "model": a["--model"], "train": a["--train"], "screens": a["--screens"],
              "licenses": a["--licenses"], "screens_dev": a["--screens-dev"], "dev_ja": a["--dev-ja"],
              "holdout": a["--holdout"], "screens_holdout": a["--screens-holdout"], "sources": a["--sources"],
              "seed": int(a["--seed"])}
        if mutate:
            mutate(rc)
        write_adapter(os.path.join(runs_root, a["--name"], "best"), {"step": 42, "run_config": rc}, a["--model"], revision)
        with open(log, "a", encoding="utf-8") as f:
            f.write("fake training\n")
        return 0
    return runner


class Base(unittest.TestCase):
    domains = ("ja_business", "deadline", "safety")

    @classmethod
    def setUpClass(cls):
        cls.tmp_ds = tempfile.TemporaryDirectory()
        cls.ds, cls.by = build_dataset(cls.tmp_ds.name, cls.domains)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_ds.cleanup()

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ic-test-")
        self.runs = os.path.join(self.tmp, "runs")
        self.base = make_base_model(self.tmp)
        self.n_pred = 0

    def pred(self, rows, rule, adapter=None, student=MockStudent, max_tokens=4096, splits=("dev",), too_long=(), base=None):
        """模擬の生徒で予測し、出どころの記録つきで書く。戻り: パス。"""
        self.n_pred += 1
        out = os.path.join(self.tmp, f"pred-{self.n_pred}.jsonl")
        base = base or self.base
        prov.predict_to_file(student(base, rule, too_long), rows, out, model_dir=base, adapter_dir=adapter,
                             max_tokens=max_tokens, splits=splits)
        return out

    def adapter_dir(self, c):
        return rj(os.path.join(c._round_dir(len(c.state["rounds"])), "train", "adapter.json"))["adapter_dir"]

    def assertRefused(self, c, fn, *needles, exc=ic.CycleError):
        """断る（例外の種類と理由）。CycleError なら状態は変わらず、候補も書かれない。"""
        with self.assertRaises(exc) as cm:
            fn()
        for n in needles:
            self.assertIn(n, str(cm.exception))
        self.assertEqual(c.state["halted"] is not None, exc is ic.CycleHalt)
        for rd in c.state["rounds"]:
            for f in ("candidate.json", "simulated_candidate.json"):
                self.assertFalse(os.path.exists(os.path.join(c._round_dir(rd["n"]), "evaluate", f)))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, expert="ja", **cfg):
        conf = {"runs_root": self.runs, "base_model": self.base, "existing": "none", "with_base": False}
        conf.update(cfg)
        ic.Cycle.init(os.path.join(self.tmp, "work"), self.ds, expert, name="t", config=conf)
        return ic.Cycle(os.path.join(self.tmp, "work")).open()

    def views(self, c):
        return c._views()

    def to_plan(self, c):
        train, dev = self.views(c)
        c.analyze(self.pred(train, first(), splits=("train",)))
        c.remedial()
        return c.plan(), train, dev

    def to_train(self, c):
        res, train, dev = self.to_plan(c)
        c.approve(res["plan_sha256"], res["run_name"])
        c.train(execute=True, runner=fake_runner_factory(self.runs), process_check=lambda: [])
        return res, train, dev


class TestFullRound(Base):
    def test_full_round_writes_candidate(self):
        c = self.make(existing="light")
        try:
            self.assertEqual(c.next_step()["stage"], "analyze")
            train, dev = self.views(c)
            self.assertTrue(all(r["domain"] in ("ja_business", "deadline") for r in train + dev))
            # 1) 弱点の抽出（train の予測だけ）
            det = c.analyze(self.pred(train, first(), splits=("train",)))
            self.assertGreater(det["mistakes"], 0)
            self.assertGreater(det["overconfident"], 0)
            weak = rj(os.path.join(c._round_dir(1), "analyze", "weakness.json"))
            self.assertTrue(weak["weak_templates"])
            # 2) 類題・品質監査・漏洩検査
            det = c.remedial()
            self.assertGreater(det["rows"], 0)
            aud = rj(os.path.join(c._round_dir(1), "remedial", "audit.json"))
            self.assertEqual(aud["errors"], [])
            self.assertEqual(aud["leak_hits"], [])
            self.assertIn("data/screens-v3/eval.jsonl", aud["existing_checked"])
            for k, v in aud["gold_position"].items():  # 類題の正解位置は回っている
                self.assertLessEqual(v["max_dev"], 0.2 if v["n"] >= 4 * int(k) else 1.0, v)
            rem = core.read_jsonl(os.path.join(c._round_dir(1), "remedial", "rows", "train.jsonl"))
            train_ids = {r["id"] for r in core.load_dataset(self.ds)["train"]}
            self.assertTrue(all(r["remedial_of"] in train_ids and r["split"] == "train" for r in rem))
            # 3) 書き出し・学習計画（dev / eval を含めない）
            res = c.plan()
            plan = rj(res["plan"])
            exp = os.path.join(c._round_dir(1), "plan", "export")
            text = core.read_jsonl(os.path.join(exp, "text_train.jsonl"))
            protected = {r["id"] for s in ("dev", "eval") for r in self.by[s]}
            pk = {k for s in ("dev", "eval") for r in self.by[s] for k in r["family_keys"] + r["content_keys"]}
            self.assertFalse({r["id"] for r in text} & protected)
            self.assertFalse({k for r in text for k in r["family_keys"] + r["content_keys"]} & pk)
            self.assertEqual(len(text), len(train) + len(rem))
            self.assertTrue(all(r["target_kind"] == "rule_soft" for r in text))
            a = ic._argv_dict(plan["argv"])
            self.assertEqual(a["--dev-ja"], ic.DEFAULTS["base_dev_ja"])  # best 選びは既存の dev-ja
            self.assertIn("holdout_text.jsonl", a["--holdout"])  # 生成した dev / eval は外すためだけに渡す
            for p in (a["--train"], a["--screens"]):
                self.assertIn(p, plan["inputs"])
            # 4) 了承なしでは学習しない
            with self.assertRaises(ic.CycleError):
                c.train(execute=True, runner=fake_runner_factory(self.runs), process_check=lambda: [])
            with self.assertRaises(ic.CycleError):
                c.approve("0" * 64, res["run_name"])
            with self.assertRaises(ic.CycleError):
                c.approve(res["plan_sha256"], "wrong-name")
            c.approve(res["plan_sha256"], res["run_name"])
            self.assertTrue(c.train(execute=False)["dry_run"])  # 表示だけ
            self.assertFalse(os.path.exists(self.runs))
            reg = c.train(execute=True, runner=fake_runner_factory(self.runs), process_check=lambda: [])
            self.assertEqual(reg["adapter_dir"], plan["expected_adapter_dir"])
            # 5) dev で比較 → 改善候補
            bp = self.pred(dev, first())
            cp = self.pred(dev, gold(0.85), self.adapter_dir(c))
            ev = c.evaluate(cp, base_pred=bp)
            self.assertEqual((ev["verdict"], ev["status"]), ("candidate", "simulated_candidate"), ev["failed"] + ev["hold"])
            self.assertGreaterEqual(ev["evidence"]["families"], 20)
            self.assertLess(ev["evidence"]["p_value"], 0.05)
            self.assertGreater(ev["delta"]["acc"], 0)
            self.assertLess(ev["delta"]["nll"], 0)
            # 模擬のサイクルは candidate.json を書かない。simulated_candidate.json はそのままではルーターが受け取らない
            self.assertFalse(os.path.exists(os.path.join(c._round_dir(1), "evaluate", "candidate.json")))
            wrapped = rj(os.path.join(c._round_dir(1), "evaluate", "simulated_candidate.json"))
            self.assertIs(wrapped["simulated"], True)
            with self.assertRaises(er.RouterError):
                er.validate_candidate(wrapped)
            cand = wrapped["candidate"]
            er.validate_candidate(cand)
            self.assertEqual(c.state["rounds"][0]["status"], "simulated_candidate")
            self.assertEqual(c.summary()["candidates"], [])
            inc = c.state["incumbent"]
            self.assertEqual(inc["adapter_sha256"], cand["adapter_sha256"])
            self.assertEqual(inc["adapter_config_sha256"],
                             core.file_sha256(os.path.join(cand["adapter_dir"], "adapter_config.json")))
            self.assertTrue(os.path.exists(prov.prov_path(os.path.join(c.work, inc["dev_pred"]["path"]))))
            self.assertEqual(c.verify_audit(), c.state["audit_n"])
            events = events_of(c)
            for e in ("init", "round_start", "analyze_done", "remedial_done", "plan_done", "approve_done", "train_start",
                      "train_exit", "train_done", "evaluate_done", "round_end"):
                self.assertIn(e, events)
            # 次の round: 候補が基準になる。予測のコマンドは候補の adapter と前の類題を使う
            nxt = c.next_step()
            self.assertEqual(nxt["stage"], "analyze")
            self.assertIn(cand["adapter_dir"], nxt["predict_command"])
            self.assertIn("--extra", nxt["predict_command"])
            self.assertIn(f"--model {self.base} --max-tokens 4096", nxt["predict_command"])
            # 元の 8bit の予測は、もう基準の予測ではない
            with self.assertRaisesRegex(ic.CycleError, "元の 8bit"):
                c.analyze(self.pred(train + rem, gold(), splits=("train",)))
            # 前の巡の類題を含む train を正しく答える → 弱点なしで round を閉じる
            det = c.analyze(self.pred(train + rem, gold(), cand["adapter_dir"], splits=("train",)))
            self.assertEqual(det["selected"], 0)
            self.assertEqual(c.state["rounds"][1]["status"], "no_weakness")
        finally:
            c.close()
        # 開き直しても照合が通る（再開）
        c2 = ic.Cycle(os.path.join(self.tmp, "work")).open()
        c2.close()

    def test_rejected_writes_no_candidate(self):
        c = self.make()
        try:
            _res, _train, dev = self.to_train(c)
            ev = c.evaluate(self.pred(dev, first(), self.adapter_dir(c)), base_pred=self.pred(dev, gold(0.7)))
            self.assertEqual(ev["verdict"], "rejected")
            self.assertTrue(ev["failed"])
            self.assertTrue(ev["lost"])
            self.assertFalse(os.path.exists(os.path.join(c._round_dir(1), "evaluate", "candidate.json")))
            self.assertEqual(c.state["rounds"][0]["status"], "rejected")
            self.assertIsNotNone(c.state["incumbent"]["dev_pred"])  # 基準の dev 予測は次の巡で使い回す
            self.assertEqual(c.state["incumbent"]["kind"], "base")
        finally:
            c.close()

    def test_regression_in_one_template_blocks(self):
        c = self.make(min_group_n=2)
        try:
            _res, _train, dev = self.to_train(c)
            # 全体は上がるが、1 つのひな形だけ全部外す
            t0 = sorted({r["template"] for r in dev})[0]
            bad = [r["id"] for r in dev if r["template"] == t0]
            self.assertTrue(any(r["gold"][0] == 1.0 for r in dev if r["template"] == t0))
            ev = c.evaluate(self.pred(dev, wrong_on(bad), self.adapter_dir(c)), base_pred=self.pred(dev, first()))
            self.assertGreater(ev["delta"]["acc"], 0)
            self.assertEqual(ev["verdict"], "rejected")
            self.assertTrue(any(t0 in f for f in ev["failed"]), ev["failed"])
        finally:
            c.close()


class TestEvidence(Base):
    """独立な族での統計判定。小さい dev で数問よくなっただけの候補は通さない。"""

    @staticmethod
    def row(i, fam, tpl="t", pair=None, keys=()):
        return {"id": str(i), "pair_id": pair or f"p{i}", "family": f"{tpl}:{fam}", "family_keys": list(keys), "template": tpl}

    def evid(self, rows, base, cand, **cfg):
        return ic.family_evidence(rows, {r["id"]: r["id"] in base for r in rows}, {r["id"]: r["id"] in cand for r in rows},
                                  dict(ic.DEFAULTS, **cfg))

    def test_signflip(self):
        self.assertEqual(ic.signflip_p([]), 1.0)
        self.assertEqual(ic.signflip_p([0, 0]), 1.0)
        self.assertAlmostEqual(ic.signflip_p([1]), 1 / 2)
        self.assertAlmostEqual(ic.signflip_p([1] * 5), 1 / 32)
        self.assertAlmostEqual(ic.signflip_p([1] * 5 + [-1]), 7 / 64)   # 符号検定と同じ
        self.assertAlmostEqual(ic.signflip_p([3, 1, -1]), 2 / 8 + 1 / 8)  # 和 3 以上: (3,1,-1) (3,-1,1) (3,1,1)
        self.assertEqual(ic.signflip_p([-1] * 5), 1.0)

    def test_independent_units_merge_shared_keys(self):
        rows = [self.row(1, "a", pair="p"), self.row(2, "b", pair="p"), self.row(3, "b"), self.row(4, "c", keys=["k"]),
                self.row(5, "d", keys=["k"]), self.row(6, "e")]
        u = ic.independent_units(rows)
        self.assertEqual(len(set(u.values())), 3)
        self.assertEqual(u["1"], u["3"])  # 組 → 族 とたどって同じ単位
        self.assertEqual(u["4"], u["5"])
        self.assertEqual(u, ic.independent_units(rows[::-1]))  # 並び順に左右されない

    def test_many_rows_in_one_family_count_once(self):
        rows = [self.row(i, "same") for i in range(30)] + [self.row(100 + i, f"f{i}", f"t{i % 3}") for i in range(30)]
        ev, hold = self.evid(rows, set(), {str(i) for i in range(30)})
        self.assertEqual((ev["families"], ev["improved"], ev["p_value"]), (31, 1, 0.5))
        self.assertEqual(len(hold), 3)  # 族の数・p・ひな形（dev の大きさは足りている）

    def test_each_threshold_holds(self):
        rows = [self.row(i, f"f{i}", f"t{i % 3}") for i in range(30)]
        ok = {str(i) for i in range(6)}
        self.assertEqual(self.evid(rows, set(), ok)[1], [])
        self.assertIn("min_dev_families", self.evid(rows[:19], set(), ok)[1][0])
        self.assertIn("min_gain_families", self.evid(rows, set(), {"0", "1", "2", "3"})[1][0])
        ev, hold = self.evid(rows, {"20", "21"}, {str(i) for i in range(7)})  # 7 勝 2 敗: p = 46/512
        self.assertAlmostEqual(ev["p_value"], 46 / 512)
        self.assertEqual([h for h in hold if "family_alpha" not in h], [])
        self.assertEqual(len(hold), 1)
        one_t = {str(i) for i in range(0, 30, 3)}
        self.assertIn("min_gain_templates", self.evid(rows, set(), one_t)[1][0])

    def test_one_question_gain_is_held(self):
        c = self.make(min_acc_gain=0.0)  # 正答率の条件を外しても、族の根拠で止まる
        try:
            _res, _train, dev = self.to_train(c)
            miss = [r["id"] for r in dev[:6]]
            ev = c.evaluate(self.pred(dev, wrong_on(miss[1:]), self.adapter_dir(c)), base_pred=self.pred(dev, wrong_on(miss)))
            self.assertEqual(len(ev["gained"]), 1)
            self.assertEqual(ev["failed"], [])
            self.assertEqual(ev["verdict"], "held")
            d = os.path.join(c._round_dir(1), "evaluate")
            self.assertFalse({"candidate.json", "simulated_candidate.json"} & set(os.listdir(d)))
            hold = rj(os.path.join(d, "hold.json"))
            self.assertEqual(hold["reasons"], ev["hold"])
            with self.assertRaises(er.RouterError):
                er.validate_candidate(hold)
            self.assertEqual(c.state["rounds"][0]["status"], "held")
            self.assertEqual(c.state["incumbent"]["kind"], "base")  # 保留の候補は基準にしない
            self.assertEqual(len(c.summary()["held"]), 1)
            self.assertEqual(c.next_step()["stage"], "analyze")
        finally:
            c.close()


class TestProvenance(Base):
    """予測の出どころの照合: 不足・取り違え・偽物は断るか止める。"""

    def ready(self):
        c = self.make()
        self.addCleanup(c.close)
        _res, _train, self.dev = self.to_train(c)
        self.ad = self.adapter_dir(c)
        self.bp = self.pred(self.dev, first())
        return c

    def cand(self, **kw):
        kw.setdefault("adapter", self.ad)
        return self.pred(kw.pop("rows", self.dev), gold(0.85), **kw)

    def test_bad_candidate_predictions_are_refused(self):
        c = self.ready()
        ev = lambda p, b=None: (lambda: c.evaluate(p, base_pred=b or self.bp))  # noqa: E731
        # 記録が無い
        p = self.cand()
        os.unlink(prov.prov_path(p))
        self.assertRefused(c, ev(p), "missing")
        # 別の adapter・元の 8bit・adapter つきの基準
        other = write_adapter(os.path.join(self.tmp, "other"), {}, self.base, val=0.2)
        self.assertRefused(c, ev(self.cand(adapter=other)), "adapters.safetensors の sha256 が違う")
        self.assertRefused(c, ev(self.cand(adapter=None)), "元の 8bit の予測")
        self.assertRefused(c, ev(self.cand(), self.cand()), "adapter つき")
        # 同じ重みで設定（scale など）だけ違う adapter
        same = os.path.join(self.tmp, "same")
        shutil.copytree(self.ad, same)
        cfg = rj(os.path.join(same, "adapter_config.json"))
        cfg["lora"]["scale"] = 9.0
        wj(os.path.join(same, "adapter_config.json"), cfg)
        self.assertRefused(c, ev(self.cand(adapter=same)), "adapter_config.json の sha256 が違う")
        # 別の基盤
        (b2 := os.path.join(self.tmp, "b2")) and shutil.copytree(self.base, b2)
        wtext(os.path.join(b2, "model.safetensors"), "other weights")
        self.assertRefused(c, ev(self.cand(base=b2)), "基盤モデルの指紋が違う")
        # 入力の違い（同じ id で中身が違う）・行の不足・飛ばした行・余分な id
        changed = [dict(self.dev[0], state=self.dev[0]["state"] + "。")] + self.dev[1:]
        self.assertRefused(c, ev(self.cand(rows=changed)), "入力の中身が違う行が 1 件")
        self.assertRefused(c, ev(self.cand(rows=self.dev[1:])), "欠けている")
        self.assertRefused(c, ev(self.cand(too_long=[self.dev[0]["id"]])), "飛ばした行")
        self.assertRefused(c, ev(self.cand(rows=self.dev + self.by["train"][:1])), "期待した入力に無い id")
        # 推論の条件（max_tokens・serve_config・コード）の違い
        self.assertRefused(c, ev(self.cand(max_tokens=2048)), "max_tokens")
        for key, val in (("serve_config_sha256", "0" * 64), ("reader", "other"), ("repeat_cache", True)):
            p = resign(self.cand(), lambda m: m["inference"].__setitem__(key, val))
            self.assertRefused(c, ev(p), key)
        p = resign(self.cand(), lambda m: m["inference"]["code_sha256"].__setitem__("jevdistill/h2o_eval.py", "0" * 64))
        self.assertRefused(c, ev(p), "推論のコード")
        p = resign(self.cand(), lambda m: m["inference"]["versions"].__setitem__("mlx", "9.9"))
        self.assertRefused(c, ev(p), "versions")
        p = resign(self.cand(), lambda m: m["inference"].__setitem__("pixels", [1, 3]))
        self.assertRefused(c, ev(p), "pixels")
        # ここまで状態は変わっていない → 正しい予測なら通る
        self.assertEqual(c.evaluate(self.cand(), base_pred=self.bp)["verdict"], "candidate")

    def test_shared_wrong_inference_is_refused(self):
        """基準と候補の条件がそろっていても、決めた条件と違えば断る。analyze の予測も同じ。"""
        c = self.ready()
        wrong = [("max_tokens", 2048), ("serve_config_sha256", "0" * 64), ("reader", "other"), ("repeat_cache", True),
                 ("blank_dir", "/x")]
        for key, val in wrong:
            ch = lambda m: m["inference"].__setitem__(key, val)  # noqa: E731
            b, p = resign(self.pred(self.dev, first()), ch), resign(self.cand(), ch)
            self.assertRefused(c, lambda: c.evaluate(p, base_pred=b), key)
        ch = lambda m: m["inference"]["code_sha256"].__setitem__("jevdistill/h2o_eval.py", "0" * 64)  # noqa: E731
        b, p = resign(self.pred(self.dev, first()), ch), resign(self.cand(), ch)
        self.assertRefused(c, lambda: c.evaluate(p, base_pred=b), "推論のコード")

    def test_incomplete_manifests_are_refused(self):
        """欄を落として指紋を作り直した記録を「違いなし」と読まない。"""
        c = self.ready()
        drops = [lambda m: m.pop("simulated"), lambda m: m.pop("inference"), lambda m: m["inference"].pop("code_sha256"),
                 lambda m: m["adapter"].pop("config_sha256"), lambda m: m["model"].pop("files"),
                 lambda m: m["input"].pop("images_verified"), lambda m: m.update(extra=1),
                 lambda m: m.update(simulated=False), lambda m: m["model"]["files"].update(x="0" * 64),
                 lambda m: m.update(schema="lora-synth-pred-prov-v0")]
        for ch in drops:
            self.assertRefused(c, lambda: c.evaluate(resign(self.cand(), ch), base_pred=self.bp), "old_format")

    def test_rewritten_predictions_halt(self):
        for what in ("pred", "manifest"):
            with self.subTest(what):
                shutil.rmtree(os.path.join(self.tmp, "work"), ignore_errors=True)
                shutil.rmtree(self.runs, ignore_errors=True)
                c = self.ready()
                p = self.cand()
                f = p if what == "pred" else prov.prov_path(p)
                wtext(f, rtext(f).replace("0.85", "0.86") if what == "pred" else rtext(f).replace('"rows": ', '"rows": 1'))
                self.assertRefused(c, lambda: c.evaluate(p, base_pred=self.bp), exc=ic.CycleHalt)
                c.close()

    def test_file_times_do_not_matter(self):
        c = self.ready()
        p = self.cand()
        for f in (p, prov.prov_path(p)):
            os.utime(f, (1, 1))
        self.assertEqual(c.evaluate(p, base_pred=self.bp)["verdict"], "candidate")

    def test_changed_registered_adapter_halts(self):
        for name in ("adapters.safetensors", "adapter_config.json"):
            with self.subTest(name):
                shutil.rmtree(os.path.join(self.tmp, "work"), ignore_errors=True)
                shutil.rmtree(self.runs, ignore_errors=True)
                c = self.ready()
                with open(os.path.join(self.ad, name), "ab") as f:
                    f.write(b" ")
                self.assertRefused(c, lambda: c.evaluate(self.cand(), base_pred=self.bp), "登録した adapter", exc=ic.CycleHalt)
                c.close()

    def test_bad_probabilities_are_refused(self):
        p = self.pred(self.by["dev"], gold())
        rows = core.read_jsonl(p)
        n = len(rows[0]["p"])
        for bad in ([math.nan] * n, [0.5] * (n + 2), [1.5, -0.5] + [0.0] * (n - 2), [], "x"):
            q = os.path.join(self.tmp, "bad.jsonl")
            core.write_jsonl(q, [dict(rows[0], p=bad)] + rows[1:])
            shutil.copyfile(prov.prov_path(p), prov.prov_path(q))
            resign(q, lambda m: m["output"].update(sha256=core.file_sha256(q)))
            with self.assertRaises(prov.ProvenanceError):
                prov.load_verified(q)

    def test_predict_refuses_swapped_files(self):
        """予測の間に基盤・adapter が変わったら書かない。上書きもしない。"""
        ad = write_adapter(os.path.join(self.tmp, "a"), {}, self.base)
        for f in (os.path.join(self.base, "model.safetensors"), os.path.join(ad, "adapter_config.json")):
            before = prov.fingerprint_inputs(self.base, ad)
            wtext(f, rtext(f) + " ")
            out = os.path.join(self.tmp, "x.jsonl")
            with self.assertRaises(prov.ProvenanceError):
                prov.predict_to_file(MockStudent(self.base, gold()), self.by["dev"][:2], out, model_dir=self.base,
                                     adapter_dir=ad, before=before)
            self.assertFalse(os.path.exists(out) or os.path.exists(prov.prov_path(out)))
        p = self.pred(self.by["dev"][:2], gold())
        with self.assertRaises(FileExistsError):
            prov.predict_to_file(MockStudent(self.base, gold()), self.by["dev"][:2], p, model_dir=self.base)

    def test_download_cache_is_not_part_of_the_model(self):
        a = prov.model_fingerprint(self.base)["sha256"]
        os.makedirs(os.path.join(self.base, ".cache", "huggingface"))
        wtext(os.path.join(self.base, ".cache", "huggingface", "x.lock"), "")
        self.assertEqual(prov.model_fingerprint(self.base)["sha256"], a)

    def test_baseline_dev_pred_at_init(self):
        dev = [r for r in self.by["dev"] if r["domain"] in ic.EXPERTS["ja"]]
        conf = {"runs_root": self.runs, "base_model": self.base, "existing": "none", "with_base": False}
        work = os.path.join(self.tmp, "w")
        with self.assertRaises(ic.CycleError):  # 欠けた予測では始めない。残骸も残さない
            ic.Cycle.init(work, self.ds, "ja", baseline_dev_pred=self.pred(dev[1:], first()), config=conf)
        self.assertEqual(os.listdir(work), [])
        c = ic.Cycle.init(work, self.ds, "ja", baseline_dev_pred=self.pred(dev, first()), config=conf)
        self.assertEqual(c.state["incumbent"]["dev_pred"]["path"], "baseline_pred_dev.jsonl")


class TestPredictScript(Base):
    """scripts/predict_lora_synth.py の、モデルを読む前の検査（CPU）と、偽の生徒での書き出し。"""

    def setUp(self):
        super().setUp()
        spec = importlib.util.spec_from_file_location("predict_lora_synth", os.path.join(ROOT, "scripts", "predict_lora_synth.py"))
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def run_main(self, *args):
        fake = type(sys)("jevdistill.h2o_student")

        class H2OStudent(MockStudent):
            def __init__(self, model_dir):
                super().__init__(model_dir, gold())

            def load_adapters(self, d):
                self.loaded = d
        H2OStudent.__module__, H2OStudent.__qualname__ = "jevdistill.h2o_student", "H2OStudent"
        fake.H2OStudent = H2OStudent
        argv = ["predict_lora_synth.py", "--data", self.ds, "--model", self.base, *args]
        with mock.patch.dict(sys.modules, {"jevdistill.h2o_student": fake}), mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(None):
            self.mod.main()

    def test_writes_verifiable_predictions(self):
        ad = write_adapter(os.path.join(self.tmp, "a"), {}, self.base)
        out = os.path.join(self.tmp, "o.jsonl")
        self.run_main("--splits", "dev", "--adapter", ad, "--out", out)
        man, rows = prov.load_verified(out)
        spec = dict(prov.adapter_fingerprint(ad))
        self.assertEqual(prov.check_against(man, rows, expected_rows=self.by["dev"], adapter=spec,
                                            model_sha256=prov.model_fingerprint(self.base)["sha256"]), [])
        self.assertEqual(prov.check_inference(man, model_dir=self.base, max_tokens=4096), [])
        self.assertIs(man["simulated"], False)

    def test_refuses_before_loading(self):
        out = os.path.join(self.tmp, "o.jsonl")
        wrong_rev = write_adapter(os.path.join(self.tmp, "r"), {}, self.base, revision="other")
        for args in (["--splits", "nope"], ["--splits", "dev", "--adapter", wrong_rev],
                     ["--splits", "dev", "--extra", os.path.join(self.ds, "dev.jsonl")]):
            with self.assertRaises(SystemExit) as cm:
                self.run_main(*args, "--out", out)
            self.assertIn("予測しない", str(cm.exception))
            self.assertFalse(os.path.exists(out))


class TestRealModeAndRouter(Base):
    """本物のサイクルの経路（偽の基盤・偽の学習を既定の場所とみなす）で候補を書き、ルーターの登録簿（一時フォルダ）が受け取る。"""

    def make_real(self):
        for k, v in (("DEFAULT_RUNS_ROOT", self.runs), ("DEFAULT_BASE_MODEL", self.base)):
            p = mock.patch.object(ic, k, v)
            p.start()
            self.addCleanup(p.stop)
        c = self.make()
        self.addCleanup(c.close)
        self.assertIs(c.state["simulation"], False)
        return c

    def test_candidate_is_accepted_by_router(self):
        c = self.make_real()
        train, dev = self.views(c)
        real = {"student": RealLookingStudent}
        self.assertRefused(c, lambda: c.analyze(self.pred(train, first(), splits=("train",))), "模擬")  # 模擬の予測は断る
        c.analyze(self.pred(train, first(), splits=("train",), **real))
        c.remedial()
        res = c.plan()
        c.approve(res["plan_sha256"], res["run_name"])
        c.train(execute=True, runner=fake_runner_factory(self.runs), process_check=lambda: [])
        ad = self.adapter_dir(c)
        bp, cp = self.pred(dev, first(), **real), self.pred(dev, gold(0.85), ad, **real)
        self.assertRefused(c, lambda: c.evaluate(self.pred(dev, gold(0.85), ad), base_pred=bp), "模擬")
        self.assertRefused(c, lambda: c.evaluate(cp, base_pred=self.pred(dev, first())), "模擬")
        ev = c.evaluate(cp, base_pred=bp)
        self.assertEqual(ev["status"], "candidate", ev["failed"] + ev["hold"])
        path = os.path.join(c._round_dir(1), "evaluate", "candidate.json")
        self.assertEqual(c.summary()["candidates"], [path])
        cand = rj(path)
        self.assertEqual(set(cand), set(er.CANDIDATE_KEYS))
        # 登録簿（一時フォルダ）に渡す: 受け取り → 人の承認 → 照合
        reg = er.Registry(os.path.join(self.tmp, "router"))
        reg.init(er.base_identity(self.base))
        entry, new = reg.submit(cand)
        self.assertTrue(new)
        self.assertEqual((entry["status"], entry["expert"], entry["adapter_sha256"]), ("candidate", "ja", cand["adapter_sha256"]))
        self.assertIsNone(reg.snapshot()["experts"]["ja"]["active"])  # 渡しただけでは有効にならない
        reg.approve(entry["id"], "tester", cand["adapter_sha256"])
        self.assertEqual(reg.snapshot()["experts"]["ja"]["active"], entry["id"])
        self.assertGreater(reg.verify_entry(entry, er.base_identity(self.base)), 0)

    def test_adapter_the_router_would_reject_is_not_registered(self):
        c = self.make()
        self.addCleanup(c.close)
        res, _train, _dev = self.to_plan(c)
        c.approve(res["plan_sha256"], res["run_name"])
        run = fake_runner_factory(self.runs, revision="other-rev")
        self.assertRefused(c, lambda: c.train(execute=True, runner=run, process_check=lambda: []), "ルーターの検査",
                           exc=ic.CycleHalt)


class TestGuards(Base):
    def test_dev_or_eval_predictions_halt_analyze(self):
        c = self.make()
        try:
            train, dev = self.views(c)
            p = self.pred(train + dev, first(), splits=("train",))
            with self.assertRaises(ic.CycleHalt):
                c.analyze(p)
            self.assertIsNotNone(c.state["halted"])
        finally:
            c.close()
        with self.assertRaises(ic.CycleError):
            ic.Cycle(os.path.join(self.tmp, "work")).open()  # 止まっている間は操作できない
        c = ic.Cycle(os.path.join(self.tmp, "work")).open(allow_halted=True)
        try:
            c.clear_halt("dev の予測を外した")
            self.assertIsNone(c.state["halted"])
            c.analyze(self.pred(train, first(), splits=("train",)))
            self.assertEqual(len(c.state["rounds"]), 1)  # 同じ round で続ける
        finally:
            c.close()

    def test_eval_predictions_halt_evaluate(self):
        c = self.make()
        try:
            _res, _train, dev = self.to_train(c)
            ev_rows = self.by["eval"][:2]
            cp = self.pred(dev + ev_rows, gold(), self.adapter_dir(c))
            bp = self.pred(dev, first())
            with self.assertRaises(ic.CycleHalt) as cm:
                c.evaluate(cp, base_pred=bp)
            self.assertIn("eval", str(cm.exception))
            self.assertFalse(os.path.exists(os.path.join(c._round_dir(1), "evaluate", "candidate.json")))
        finally:
            c.close()

    def test_training_waits_for_production_and_approval_is_single_use(self):
        c = self.make()
        try:
            res, _train, _dev = self.to_plan(c)
            c.approve(res["plan_sha256"], res["run_name"])
            with self.assertRaises(ic.CycleError):
                c.train(execute=True, runner=fake_runner_factory(self.runs),
                        process_check=lambda: [{"pid": 1, "command": "python scripts/train_h2o_student.py --name v3-s4"}])
            self.assertNotIn("train_started", c.state["rounds"][0])
            self.assertFalse(os.path.exists(self.runs))

            def failing(argv, cwd, env, log):
                return 1
            with self.assertRaises(ic.CycleHalt):
                c.train(execute=True, runner=failing, process_check=lambda: [])
        finally:
            c.close()
        c = ic.Cycle(os.path.join(self.tmp, "work")).open(allow_halted=True)
        try:
            c.clear_halt("学習の失敗を確かめた")
            with self.assertRaises(ic.CycleError):  # 同じ了承でもう一度は回さない
                c.train(execute=True, runner=fake_runner_factory(self.runs), process_check=lambda: [])
            c.redo("approve", "了承を取り直す")
            plan, sha = c._load_plan(c._current_round())
            c.approve(sha, plan["run_name"])
            c.train(execute=True, runner=fake_runner_factory(self.runs), process_check=lambda: [])
            self.assertIn("train", c.state["rounds"][0]["stages"])
        finally:
            c.close()

    def test_changed_inputs_after_approval_stop_training(self):
        c = self.make()
        try:
            res, _train, _dev = self.to_plan(c)
            c.approve(res["plan_sha256"], res["run_name"])
            exp = os.path.join(c._round_dir(1), "plan", "export", "text_train.jsonl")
            with open(exp, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": "injected", "source": "x"}) + "\n")
            with self.assertRaises(ic.CycleHalt):
                c.train(execute=True, runner=fake_runner_factory(self.runs), process_check=lambda: [])
            self.assertFalse(os.path.exists(self.runs))
        finally:
            c.close()

    def test_register_rejects_foreign_adapter(self):
        c = self.make()
        try:
            res, _train, _dev = self.to_plan(c)
            c.approve(res["plan_sha256"], res["run_name"])
            fake = fake_runner_factory(self.runs, mutate=lambda rc: rc.update(train="/somewhere/else.jsonl"))
            with self.assertRaises(ic.CycleHalt) as cm:
                c.train(execute=True, runner=fake, process_check=lambda: [])
            self.assertIn("run_config", str(cm.exception))
        finally:
            c.close()

    def test_tampering_is_detected(self):
        c = self.make()
        try:
            train, _dev = self.views(c)
            c.analyze(self.pred(train, first(), splits=("train",)))
        finally:
            c.close()
        work = os.path.join(self.tmp, "work")
        # 1) 出力の書き換え
        mp = os.path.join(work, "round-001", "analyze", "mistakes.jsonl")
        orig = rtext(mp)
        wtext(mp, orig + "\n")
        with self.assertRaises(ic.CycleHalt):
            ic.Cycle(work).open()
        wtext(mp, orig)
        c = ic.Cycle(work).open(allow_halted=True)
        c.clear_halt("戻した")
        c.close()
        # 2) 監査記録の書き換え
        lines = rtext(os.path.join(work, "audit.jsonl")).splitlines()
        e = json.loads(lines[1])
        e["detail"]["train_rows"] = 999
        lines[1] = json.dumps(e, ensure_ascii=False)
        wtext(os.path.join(work, "audit.jsonl"), "\n".join(lines) + "\n")
        with self.assertRaises(ic.CycleHalt):
            ic.Cycle(work).open()

    def test_resume_after_crash_and_stale_lock(self):
        c = self.make()
        train, _dev = self.views(c)
        c.analyze(self.pred(train, first(), splits=("train",)))
        orig = ic.make_remedial_balanced

        def crash(*a, **k):
            raise KeyboardInterrupt  # 途中で落ちた（halt にしない種類）
        ic.make_remedial_balanced = crash
        try:
            with self.assertRaises(KeyboardInterrupt):
                c.remedial()
        finally:
            ic.make_remedial_balanced = orig
        # ロックを残したまま死んだことにする
        c._locked = False
        wj(c.lock_path, {"pid": 999999, "t": "x"})
        work = os.path.join(self.tmp, "work")
        c = ic.Cycle(work).open()
        try:
            self.assertTrue(any(n.startswith("remedial.incomplete-") for n in os.listdir(c._round_dir(1))))
            self.assertEqual(c.next_step()["stage"], "remedial")
            self.assertGreater(c.remedial()["rows"], 0)
            events = events_of(c)
            self.assertIn("stale_lock_removed", events)
            self.assertIn("incomplete_moved", events)
        finally:
            c.close()

    def test_concurrent_use_is_refused(self):
        c = self.make()
        try:
            with self.assertRaises(ic.CycleError):
                ic.Cycle(c.work).open()
        finally:
            c.close()

    def test_remedial_rotates_gold_position(self):
        """類題の 1 問目の正解位置は、cycle の版でも synth_score.make_remedial でも 1 か所に固定されない。"""
        from jevdistill import synth_score as sc
        train = [r for r in self.by["train"] if r["template"] == "jb_route_choice"]
        self.assertTrue(train)
        mist = [{"id": r["id"], "reason": "wrong"} for r in train if r["id"].endswith("-0")]
        new, _m = ic.make_remedial_balanced(self.ds, mist, os.path.join(self.tmp, "bal"), 3, per_item=2)
        direct, _m = sc.make_remedial(self.ds, mist, os.path.join(self.tmp, "direct"), 3, per_item=2)
        for rows in (new, direct):
            self.assertGreater(len({r["gold"].index(1.0) for r in rows if r["id"].endswith("-0")}), 1)
            self.assertEqual(core.check_rows({"train": rows, "dev": self.by["dev"], "eval": self.by["eval"]})["errors"], [])
        self.assertFalse({r["pair_id"] for r in new} & {r["pair_id"] for r in direct})

    def test_refused_operations_are_audited(self):
        c = self.make()
        try:
            with self.assertRaises(ic.CycleError):
                c.remedial()
            self.assertIn("refused", events_of(c))
            self.assertEqual(c.verify_audit(), c.state["audit_n"])
        finally:
            c.close()

    def test_leak_and_teacher_scans(self):
        dev = self.by["dev"]
        pk = ic.ProtectedKeys(dev + self.by["eval"])
        copy = dict(dev[0], id="x", split="train")
        self.assertTrue(pk.hits([copy]))
        clean = [r for r in self.by["train"]]
        self.assertEqual(pk.hits(clean), [])
        self.assertTrue(ic.teacher_violations([{"id": "a", "source": "jev_teacher"}]))
        self.assertTrue(ic.teacher_violations([{"id": "a", "label_source": "Gemini-Decision-1"}]))
        self.assertEqual(ic.teacher_violations(clean), [])

    def test_reserved_train_args_and_bad_expert(self):
        with self.assertRaises(ic.CycleError):
            ic.Cycle.init(os.path.join(self.tmp, "w1"), self.ds, "ja", config={"train_args": ["--resume"]})
        with self.assertRaises(ic.CycleError):
            ic.Cycle.init(os.path.join(self.tmp, "w2"), self.ds, "router")
        with self.assertRaises(ValueError):
            ic.validate_candidate({"schema_version": 1, "expert": "ja", "adapter_dir": "rel", "adapter_sha256": "0" * 64,
                                   "status": "candidate"})
        with self.assertRaises(ValueError):
            ic.validate_candidate({"schema_version": 1, "expert": "ja", "adapter_dir": "/a", "adapter_sha256": "0" * 64,
                                   "status": "candidate", "extra": 1})

    def test_real_training_refused_with_test_runs_root(self):
        c = self.make()
        try:
            res, _t, _d = self.to_plan(c)
            c.approve(res["plan_sha256"], res["run_name"])
            with self.assertRaises(ic.CycleError):  # runner を渡さない = 本物の subprocess。試験用の runs_root では拒否
                c.train(execute=True, process_check=lambda: [])
        finally:
            c.close()

    def test_mcnemar(self):
        self.assertEqual(ic.mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(ic.mcnemar_p(0, 6), 2 / 64)
        self.assertAlmostEqual(ic.mcnemar_p(3, 3), 1.0)


class TestCLI(Base):
    def test_cli_init_status_analyze(self):
        work = os.path.join(self.tmp, "cli")
        py = sys.executable
        cli = os.path.join(ROOT, "scripts", "improvement_cycle.py")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run([py, cli, "init", "--work", work, "--dataset", self.ds, "--expert", "operation",
                            "--domains", "safety", "--set", f"runs_root={self.runs}", "--set", "existing=none",
                            "--set", f"base_model={self.base}",
                            "--set", "with_base=false", "--train-arg=--steps", "--train-arg=10"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        st = json.loads(r.stdout)
        self.assertEqual(st["expert"], "operation")
        self.assertEqual(st["next"]["stage"], "analyze")
        train = core.read_jsonl(os.path.join(work, "views", "train", "train.jsonl"))
        pp = self.pred(train, first(), splits=("train",))
        r = subprocess.run([py, cli, "analyze", "--work", work, "--pred", pp], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = subprocess.run([py, cli, "approve", "--work", work, "--plan-sha", "0" * 64, "--run-name", "x"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 2)  # plan より前の approve は使い方の誤り
        r = subprocess.run([py, cli, "verify", "--work", work], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)


@unittest.skipUnless(HAVE_PIL and HAVE_FONTS, "Pillow かヒラギノが無い")
class TestImageExpert(Base):
    domains = ("screen", "state_change")

    @classmethod
    def setUpClass(cls):
        cls.tmp_ds = tempfile.TemporaryDirectory()
        cls.ds, cls.by = build_dataset(cls.tmp_ds.name, cls.domains, rows={"screen": 8, "state_change": 8},
                                       eval_pairs=1, dev_pairs=2)

    def test_image_round_small_dev_is_held(self):
        c = self.make(expert="image")
        try:
            _res, _train, dev = self.to_train(c)
            rem = core.read_jsonl(os.path.join(c._round_dir(1), "remedial", "rows", "train.jsonl"))
            self.assertTrue(rem)
            for r in rem:
                for p in r["images"]:
                    self.assertTrue(os.path.isabs(p) and p.startswith(c.work))
            scr = core.read_jsonl(os.path.join(c._round_dir(1), "plan", "export", "screens_train.jsonl"))
            dev_img = {s for r in self.by["dev"] + self.by["eval"] for s in r["image_sha256"]}
            self.assertFalse({s for r in scr for s in r["image_sha256"]} & dev_img)
            bp = self.pred(dev, first())
            cp = self.pred(dev, gold(0.85), self.adapter_dir(c))
            ev = c.evaluate(cp, base_pred=bp)
            # この dev は族が 20 未満: 全問正解でも保留になる
            self.assertLess(ev["evidence"]["families"], 20)
            self.assertEqual((ev["failed"], ev["verdict"]), ([], "held"))
            self.assertTrue(any("min_dev_families" in h for h in ev["hold"]))
        finally:
            c.close()


    def test_changed_image_stops_prediction(self):
        row = next(r for r in self.by["dev"] if r.get("images"))
        p = os.path.join(self.tmp, "x.png")
        wtext(p, "other pixels")
        with self.assertRaises(prov.ProvenanceError):
            self.pred([dict(row, images=[p] + row["images"][1:])], gold())
        man, _rows = prov.load_verified(self.pred([row], gold()))
        self.assertEqual(man["input"]["images_verified"], len(row["images"]))


if __name__ == "__main__":
    unittest.main()
