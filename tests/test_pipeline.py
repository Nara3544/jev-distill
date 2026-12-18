"""模擬データでのテスト（教材もモデルもダウンロードしない）。  python -m unittest discover -s tests

- licenses.json の保留（hold）と prepare_data の件数（train_sources.json）
- evaluate.py のメモリ計測（再帰しない・最大値と現在値を取り違えない）
- torch があれば: 乱数初期化の小さな ModernBERT と手作りトークナイザで
  train_encoder.py → evaluate.py を MPS（なければ CPU）で通す
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jevdistill import memory, schema  # noqa: E402

HOLD = {"medqa", "case_hold", "ecthr_a", "ecthr_b", "ledgar", "scotus", "unfair_tos", "headqa", "cmb", "jevforge", "openbookqa"}
HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
OFFLINE = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def row(i, source, n_opt=3, state=None):
    tgt = [0.6] + [0.4 / (n_opt - 1)] * (n_opt - 1)
    return {"id": f"{source}-{i}", "type": "choice", "state": state or f"state {source} {i}",
            "question": f"question {i}", "options": [f"opt{j}" for j in range(n_opt)],
            "train_target": tgt, "gold_target": [1.0] + [0.0] * (n_opt - 1), "source": source}


class TestLicenses(unittest.TestCase):
    def test_hold_sources(self):
        lic = json.load(open(os.path.join(ROOT, "licenses.json")))["sources"]
        self.assertEqual({k for k, v in lic.items() if v["tier"] == "hold"}, HOLD)
        for k in HOLD:
            self.assertTrue(lic[k].get("hold_reason"), k)

    def test_policies_never_take_hold(self):
        pd = load_script("prepare_data")
        for name, tiers in pd.POLICIES.items():
            if tiers is not None:
                self.assertNotIn("hold", tiers, name)


class TestPrepareData(unittest.TestCase):
    def setUp(self):
        self.pd = load_script("prepare_data")
        self.lic = json.load(open(os.path.join(ROOT, "licenses.json")))["sources"]
        jeval = [{"id": "e0", "type": "choice", "state": "leaked state", "question": "leaked q",
                  "options": ["a", "b"], "gold_target": [1, 0]}]
        self.ev = {"test": jeval}

    def _tr(self, with_val):
        train = [row(i, "aqua") for i in range(30)] + [row(i, "winogrande") for i in range(20)] + \
                [row(i, "medqa") for i in range(7)] + [row(i, "ledgar") for i in range(5)] + \
                [row(i, "jevforge") for i in range(4)] + [row(i, "reclor") for i in range(6)] + \
                [row(i, "typed-decisions") for i in range(3)] + [row(i, "boolq") for i in range(2)] + \
                [row(i, None) for i in range(2)]
        leak = row(99, "aqua")
        leak.update(state="Leaked  STATE", question="leaked q")  # 空白と大文字が違っても重複
        train.append(leak)
        tr = {"train": train}
        if with_val:
            tr["validation"] = [row(100 + i, "aqua") for i in range(4)] + [row(100, "headqa")]
        return tr

    def test_strict_counts_match_written_train(self):
        quiet = lambda *a, **k: None  # noqa: E731
        train, val, jeval, man = self.pd.build_splits(self._tr(True), self.ev, self.lic, "strict", log=quiet)
        self.assertEqual(man["rows"], {"train": len(train), "val": len(val), "jeval": 1})
        self.assertEqual({k: v["rows"] for k, v in man["used"].items()}, {"aqua": 30, "winogrande": 20})
        self.assertEqual(sum(v["rows"] for v in man["used"].values()), len(train))
        self.assertFalse({r["source"] for r in train + val} & HOLD)
        self.assertEqual(man["convert_stats"]["train"]["dropped_jeval_overlap"], 1)
        for s in ("medqa", "ledgar", "jevforge", "reclor", "typed-decisions", "boolq", "None"):
            self.assertIn(s, {str(k) for k in man["dropped_by_license"]["train"]})
        self.assertEqual(man["dropped_by_license"]["validation"], {"headqa": 1})

    def test_split_from_train_not_counted_as_train(self):
        # validation が無いときは train から 2000 問を val に回す。val に回した分を used に数えない
        tr = {"train": [row(i, "aqua") for i in range(2100)] + [row(i, "qasc") for i in range(300)]}
        quiet = lambda *a, **k: None  # noqa: E731
        train, val, _, man = self.pd.build_splits(tr, self.ev, self.lic, "strict", log=quiet)
        self.assertEqual(len(val), 2000)
        self.assertEqual(len(train), 400)
        self.assertEqual(sum(v["rows"] for v in man["used"].values()), 400)
        self.assertEqual(sum(man["val_sources"].values()), 2000)
        self.assertEqual(man["used"], {k: {"rows": n, **self.lic[k]} for k, n in
                                       self.pd.count_sources(train).items()})

    def test_limit_reflected(self):
        quiet = lambda *a, **k: None  # noqa: E731
        train, val, _, man = self.pd.build_splits(self._tr(True), self.ev, self.lic, "strict", limit=10, log=quiet)
        self.assertEqual(len(train), 10)
        self.assertEqual(sum(v["rows"] for v in man["used"].values()), 10)
        self.assertEqual(man["limit"], 10)

    def test_all_marks_hold(self):
        quiet = lambda *a, **k: None  # noqa: E731
        _, _, _, man = self.pd.build_splits(self._tr(True), self.ev, self.lic, "all", log=quiet)
        self.assertEqual(set(man["includes_hold_sources"]), {"medqa", "ledgar", "jevforge"})

    def test_check_policy(self):
        quiet = lambda *a, **k: None  # noqa: E731
        _, _, _, man = self.pd.build_splits(self._tr(True), self.ev, self.lic, "check", log=quiet)
        self.assertIn("typed-decisions", man["used"])
        self.assertFalse(set(man["used"]) & HOLD)

    def test_write_outputs(self):
        quiet = lambda *a, **k: None  # noqa: E731
        train, val, jeval, man = self.pd.build_splits(self._tr(True), self.ev, self.lic, "strict", log=quiet)
        with tempfile.TemporaryDirectory() as d:
            self.pd.write_outputs(d, train, val, jeval, man)
            written = list(schema.read_jsonl(os.path.join(d, "train.jsonl")))
            m = json.load(open(os.path.join(d, "train_sources.json")))
            self.assertEqual(sum(v["rows"] for v in m["used"].values()), len(written))


@unittest.skipUnless(sys.platform == "darwin", "phys_footprint は macOS だけ")
class TestMemory(unittest.TestCase):
    def test_interval_peak_sees_temporary_allocation(self):
        import mmap
        m = memory.FootprintMeter().start()
        buf = mmap.mmap(-1, 200_000_000)
        for i in range(0, len(buf), 4096):
            buf[i] = 1
        buf.close()
        r = m.stop()
        self.assertIsNone(r.get("memory_error"))
        self.assertGreater(r["phys_footprint_peak_gb"], r["phys_footprint_end_gb"] + 0.15)
        self.assertGreaterEqual(r["phys_footprint_lifetime_max_gb"], r["phys_footprint_peak_gb"])

    def test_evaluate_memory_helpers_do_not_recurse(self):
        ev = load_script("evaluate")
        self.assertFalse(hasattr(ev, "peak_memory"))
        if importlib.util.find_spec("mlx") is None:
            err = ev.accel_reset("llm")  # 以前は自分を呼び続けて RecursionError を握りつぶしていた
            self.assertIn("ModuleNotFoundError", err)
            self.assertIn("accel_memory_error", ev.accel_memory("llm"))
        if HAS_TORCH:
            r = ev.accel_memory("encoder")
            self.assertNotIn("peak", " ".join(r))  # MPS は現在値。最大値の名前を付けない


def make_tiny_backbone(path):
    """乱数初期化の小さな ModernBERT と手作りのトークナイザを保存する（ダウンロードしない）。"""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + \
        "[choice] [yes/no] [score] State: no yes opt0 opt1 opt2 opt3 question state a b".split() + \
        [str(i) for i in range(200)] + ["aqua", "winogrande", "leaked", "q"]
    vocab = {w: i for i, w in enumerate(dict.fromkeys(words))}
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                                  sep_token="[SEP]", mask_token="[MASK]")
    cfg = ModernBertConfig(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                           num_attention_heads=4, max_position_embeddings=512, pad_token_id=0, cls_token_id=2,
                           sep_token_id=3, bos_token_id=2, eos_token_id=3, global_attn_every_n_layers=1,
                           local_attention=64)
    ModernBertModel(cfg).save_pretrained(path)
    tok.save_pretrained(path)


@unittest.skipUnless(HAS_TORCH, "torch / transformers が無い")
class TestTinyEndToEnd(unittest.TestCase):
    def test_train_then_evaluate(self):
        with tempfile.TemporaryDirectory() as d:
            bb = os.path.join(d, "tiny-bb")
            make_tiny_backbone(bb)
            cfg = json.load(open(os.path.join(ROOT, "config.json")))
            cfg["encoder"].update(max_len=128, batch_size=4, grad_accum=2, epochs=1, save_every_steps=1000)
            cfg_path = os.path.join(d, "config.json")
            json.dump(cfg, open(cfg_path, "w"))
            recs = [schema.normalize(row(i, "aqua", n_opt=2 + i % 3), i) for i in range(24)]
            noul = {"id": "n0", "type": "noul", "state": "state 1", "question": "question 1",
                    "train_target": [0.3, 0.7], "gold_target": [0, 1], "source": "aqua"}
            recs.append(schema.normalize(noul))
            data = os.path.join(d, "train.jsonl")
            schema.write_jsonl(data, recs)
            out = os.path.join(d, "run")
            r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts/train_encoder.py"), "--config", cfg_path,
                                "--backbone", bb, "--out", out, "--train", data, "--val", data, "--val-kl", data,
                                "--max-steps", "3", "--log", os.path.join(d, "train.jsonl.log")],
                               capture_output=True, text=True, env=OFFLINE, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            self.assertTrue(os.path.exists(os.path.join(out, "final", "head.pt")))
            self.assertTrue(os.path.exists(os.path.join(out, "best", "head.pt")))  # val で最良の版
            out = os.path.join(out, "final")
            res_dir = os.path.join(d, "results")
            r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts/evaluate.py"), "--backend", "encoder",
                                "--model", out, "--name", "tiny", "--data", data, "--val", data,
                                "--fit-temperature", "--results-dir", res_dir],
                               capture_output=True, text=True, env=OFFLINE, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            res = json.load(open(os.path.join(res_dir, "tiny.json")))
            self.assertEqual(res["n_total"], 25)
            self.assertIsNotNone(res["peak_memory_gb"])
            self.assertGreater(res["peak_memory_gb"], 0.01)
            self.assertIn(res["memory"]["phys_footprint_peak_scope"], ("eval_interval", "process_lifetime"))
            self.assertTrue(os.path.exists(os.path.join(out, "calibration.json")))
            self.assertEqual(sum(1 for _ in schema.read_jsonl(os.path.join(res_dir, "tiny.preds.jsonl"))), 25)


if __name__ == "__main__":
    unittest.main()
