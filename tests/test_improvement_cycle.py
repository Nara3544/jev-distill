"""専門 LoRA の自動改善サイクル（jevdistill/improvement_cycle.py）の模擬一巡テスト。オフライン・CPU だけ。一時フォルダにだけ書く。

    .venv-h2o/bin/python -m unittest tests/test_improvement_cycle.py

モデル・GPU・学習は使わない。予測は決定則（先頭を 0.9 で選ぶ・正解を 0.85 で選ぶなど）、学習は偽の runner
（一時フォルダに adapters.safetensors と adapter_config.json を書くだけ）で置き換える。
"""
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

from jevdistill import improvement_cycle as ic  # noqa: E402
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


def write_preds(path, rows, kind, conf=0.9):
    """kind: first（先頭を conf で）/ last（末尾を conf で）/ gold（正解を conf で）"""
    out = []
    for r in rows:
        n = len(r["gold"])
        k = {"first": 0, "last": n - 1}.get(kind)
        if kind == "gold":
            k = r["gold"].index(1.0)
        p = [(1.0 - conf) / (n - 1)] * n
        p[k] = conf
        out.append({"id": r["id"], "p": p})
    core.write_jsonl(path, out)
    return path


def fake_runner_factory(runs_root, mutate=None):
    def runner(argv, cwd, env, log):
        a = ic._argv_dict(argv)
        d = os.path.join(runs_root, a["--name"], "best")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "adapters.safetensors"), "wb") as f:
            f.write(os.urandom(256))
        rc = {"name": a["--name"], "model": a["--model"], "train": a["--train"], "screens": a["--screens"],
              "licenses": a["--licenses"], "screens_dev": a["--screens-dev"], "dev_ja": a["--dev-ja"],
              "holdout": a["--holdout"], "screens_holdout": a["--screens-holdout"], "sources": a["--sources"],
              "seed": int(a["--seed"])}
        if mutate:
            mutate(rc)
        cfg = {"base_model_dir": os.path.relpath(a["--model"], ROOT), "lora": {"rank": 16}, "step": 42, "run_config": rc}
        wj(os.path.join(d, "adapter_config.json"), cfg)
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

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, expert="ja", **cfg):
        conf = {"runs_root": self.runs, "existing": "none", "with_base": False}
        conf.update(cfg)
        ic.Cycle.init(os.path.join(self.tmp, "work"), self.ds, expert, name="t", config=conf)
        return ic.Cycle(os.path.join(self.tmp, "work")).open()

    def views(self, c):
        return c._views()

    def to_plan(self, c):
        train, dev = self.views(c)
        c.analyze(write_preds(os.path.join(self.tmp, "pt.jsonl"), train, "first"))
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
            det = c.analyze(write_preds(os.path.join(self.tmp, "pt.jsonl"), train, "first"))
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
            bp = write_preds(os.path.join(self.tmp, "bd.jsonl"), dev, "first")
            cp = write_preds(os.path.join(self.tmp, "cd.jsonl"), dev, "gold", conf=0.85)
            ev = c.evaluate(cp, base_pred=bp)
            self.assertTrue(ev["improved"], ev["failed"])
            self.assertGreater(ev["delta"]["acc"], 0)
            self.assertLess(ev["delta"]["nll"], 0)
            cand = rj(os.path.join(c._round_dir(1), "evaluate", "candidate.json"))
            self.assertEqual(set(cand), {"schema_version", "expert", "adapter_dir", "adapter_sha256", "status"})
            self.assertEqual(cand["schema_version"], 1)
            self.assertEqual(cand["expert"], "ja")
            self.assertEqual(cand["status"], "candidate")
            self.assertTrue(os.path.isabs(cand["adapter_dir"]))
            self.assertEqual(cand["adapter_sha256"],
                             core.file_sha256(os.path.join(cand["adapter_dir"], "adapters.safetensors")))
            if importlib.util.find_spec("jevdistill.expert_router") is not None:  # ルーター側の受け取り検査（読むだけ）
                from jevdistill import expert_router
                expert_router.validate_candidate(cand)
            self.assertEqual(c.state["rounds"][0]["status"], "candidate")
            self.assertEqual(c.state["incumbent"]["adapter_sha256"], cand["adapter_sha256"])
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
            # 前の巡の類題を含む train を正しく答える → 弱点なしで round を閉じる
            det = c.analyze(write_preds(os.path.join(self.tmp, "pt2.jsonl"), train + rem, "gold"))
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
            bp = write_preds(os.path.join(self.tmp, "bd.jsonl"), dev, "gold", conf=0.7)
            cp = write_preds(os.path.join(self.tmp, "cd.jsonl"), dev, "first")
            ev = c.evaluate(cp, base_pred=bp)
            self.assertFalse(ev["improved"])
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
            bp = write_preds(os.path.join(self.tmp, "bd.jsonl"), dev, "first")
            # 全体は上がるが、1 つのひな形だけ全部外す
            t0 = sorted({r["template"] for r in dev})[0]
            rows = []
            for r in dev:
                n = len(r["gold"])
                k = r["gold"].index(1.0)
                if r["template"] == t0:
                    k = (k + 1) % n
                p = [0.1 / (n - 1)] * n
                p[k] = 0.9
                rows.append({"id": r["id"], "p": p})
            cp = os.path.join(self.tmp, "cd.jsonl")
            core.write_jsonl(cp, rows)
            base_t0 = sum(1 for r in dev if r["template"] == t0 and r["gold"][0] == 1.0)
            ev = c.evaluate(cp, base_pred=bp)
            if base_t0:
                self.assertFalse(ev["improved"])
                self.assertTrue(any(t0 in f for f in ev["failed"]) or ev["lost"])
        finally:
            c.close()


class TestGuards(Base):
    def test_dev_or_eval_predictions_halt_analyze(self):
        c = self.make()
        try:
            train, dev = self.views(c)
            p = write_preds(os.path.join(self.tmp, "p.jsonl"), train + dev, "first")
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
            c.analyze(write_preds(os.path.join(self.tmp, "p2.jsonl"), train, "first"))
            self.assertEqual(len(c.state["rounds"]), 1)  # 同じ round で続ける
        finally:
            c.close()

    def test_eval_predictions_halt_evaluate(self):
        c = self.make()
        try:
            _res, _train, dev = self.to_train(c)
            ev_rows = self.by["eval"][:2]
            cp = write_preds(os.path.join(self.tmp, "cd.jsonl"), dev + ev_rows, "gold")
            bp = write_preds(os.path.join(self.tmp, "bd.jsonl"), dev, "first")
            with self.assertRaises(ic.CycleHalt) as cm:
                c.evaluate(cp, base_pred=bp)
            self.assertIn("eval", str(cm.exception))
            self.assertFalse(os.path.exists(os.path.join(c._round_dir(1), "evaluate", "candidate.json")))
        finally:
            c.close()

    def test_missing_dev_predictions_halt(self):
        c = self.make()
        try:
            _res, _train, dev = self.to_train(c)
            cp = write_preds(os.path.join(self.tmp, "cd.jsonl"), dev[1:], "gold")
            bp = write_preds(os.path.join(self.tmp, "bd.jsonl"), dev, "first")
            with self.assertRaises(ic.CycleHalt):
                c.evaluate(cp, base_pred=bp)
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
            c.analyze(write_preds(os.path.join(self.tmp, "p.jsonl"), train, "first"))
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
        c.analyze(write_preds(os.path.join(self.tmp, "p.jsonl"), train, "first"))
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
        """既存の synth_score.make_remedial は類題の 1 問目の正解がいつも先頭になる。cycle の版は回す。"""
        from jevdistill import synth_score as sc
        train = [r for r in self.by["train"] if r["template"] == "jb_route_choice"]
        self.assertTrue(train)
        mist = [{"id": r["id"], "reason": "wrong"} for r in train if r["id"].endswith("-0")]
        new, _m = ic.make_remedial_balanced(self.ds, mist, os.path.join(self.tmp, "bal"), 3, per_item=2)
        old, _m = sc.make_remedial(self.ds, mist, os.path.join(self.tmp, "old"), 3, per_item=2)
        first = lambda rows: [r["gold"].index(1.0) for r in rows if r["id"].endswith("-0")]  # noqa: E731
        self.assertEqual(set(first(old)), {0})  # 既存の版の偏り（変えていない）
        self.assertGreater(len(set(first(new))), 1)
        self.assertEqual(core.check_rows({"train": new, "dev": self.by["dev"], "eval": self.by["eval"]})["errors"], [])
        self.assertFalse({r["pair_id"] for r in new} & {r["pair_id"] for r in old})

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
                            "--set", "with_base=false", "--train-arg=--steps", "--train-arg=10"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        st = json.loads(r.stdout)
        self.assertEqual(st["expert"], "operation")
        self.assertEqual(st["next"]["stage"], "analyze")
        train = core.read_jsonl(os.path.join(work, "views", "train", "train.jsonl"))
        pp = write_preds(os.path.join(self.tmp, "p.jsonl"), train, "first")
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

    def test_image_round_to_candidate(self):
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
            bp = write_preds(os.path.join(self.tmp, "bd.jsonl"), dev, "first")
            cp = write_preds(os.path.join(self.tmp, "cd.jsonl"), dev, "gold", conf=0.85)
            self.assertTrue(c.evaluate(cp, base_pred=bp)["improved"])
            cand = rj(os.path.join(c._round_dir(1), "evaluate", "candidate.json"))
            self.assertEqual(cand["expert"], "image")
        finally:
            c.close()


if __name__ == "__main__":
    unittest.main()
