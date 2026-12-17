"""Offline fake model packs for prompt loader isolation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from jevdistill import h2o_prompt


class TestPromptShimIsolation(unittest.TestCase):
    def setUp(self):
        self.codes = {}
        self.loads = []
        self.start_cache = patch.object(h2o_prompt, "_SHIMS", {}, create=True)
        self.start_cache.start()
        self.addCleanup(self.start_cache.stop)
        # Old versions use the single global; reset it so each regression test is isolated.
        if hasattr(h2o_prompt, "_SHIM"):
            old_cache = patch.object(h2o_prompt, "_SHIM", None)
            old_cache.start()
            self.addCleanup(old_cache.stop)

        realpath = patch.object(h2o_prompt.os.path, "realpath", side_effect=lambda p: p.replace("/alias_A/", "/model_A/"))
        realpath.start()
        self.addCleanup(realpath.stop)

        def spec(name, path):
            def run(mod):
                self.loads.append((path, sys.dont_write_bytecode))
                if path not in self.codes:
                    raise FileNotFoundError(path)
                exec(self.codes[path], mod.__dict__)
            return SimpleNamespace(loader=SimpleNamespace(exec_module=run), name=name, path=path)

        def module_from_spec(spec):
            from types import ModuleType
            mod = ModuleType(spec.name)
            mod.__file__ = spec.path
            return mod

        factory = patch.object(h2o_prompt.importlib.util, "spec_from_file_location", side_effect=spec)
        make_module = patch.object(h2o_prompt.importlib.util, "module_from_spec", side_effect=module_from_spec)
        for p in (factory, make_module):
            p.start()
            self.addCleanup(p.stop)

    def set_code(self, pack, prefix):
        self.codes[f"/{pack}/h2o_lightning_shim.py"] = f"""
VISION_SLOT = {prefix!r}

class Contract:
    state_compact = False
    labels = ["A", "B"]
    def __init__(self, cfg, env):
        self.temperature_by_type = {{"choice": cfg["temperature"]}}
        self.image_temperature = cfg["temperature"]
    def question_prompt(self, state, q):
        return VISION_SLOT + ":" + state, ["a", "b"], ["x", "y"], self.labels

def render_state(state, compact):
    return state
"""

    def test_distinct_model_packs_and_alias_reuse(self):
        start_path = list(sys.path)
        self.set_code("model_A", "alpha")
        self.set_code("model_B", "beta")
        config = lambda file, **_: io.StringIO('{"temperature": 0.75}' if file.startswith("/model_A") else '{"temperature": 1.25}')
        with patch("builtins.open", side_effect=config):
            a = h2o_prompt.H2OPrompt("/model_A")
            b = h2o_prompt.H2OPrompt("/model_B")
        self.assertEqual(a.text_prompt("x", {})[0], "alpha:x")
        self.assertEqual(b.text_prompt("x", {})[0], "beta:x")
        self.assertEqual(a.temperature_for("choice", False), .75)
        self.assertEqual(b.temperature_for("choice", False), 1.25)
        self.assertIs(a.shim, h2o_prompt.load_shim("/alias_A"))
        self.assertIsNot(a.shim, b.shim)
        self.assertNotEqual(a.shim.__name__, b.shim.__name__)
        self.assertEqual(sys.path, start_path)
        self.assertNotIn(a.shim.__name__, sys.modules)
        self.assertNotIn(b.shim.__name__, sys.modules)
        self.assertEqual(len(self.loads), 2)

    def test_failure_does_not_poison_other_or_repaired_pack(self):
        self.set_code("model_A", "alpha")
        original = sys.dont_write_bytecode
        a = h2o_prompt.load_shim("/model_A")
        with self.assertRaises(FileNotFoundError):
            h2o_prompt.load_shim("/model_missing")
        self.assertIs(sys.dont_write_bytecode, original)
        path = "/model_B/h2o_lightning_shim.py"
        self.codes[path] = "raise SyntaxError('invalid stub')"
        with self.assertRaises(SyntaxError):
            h2o_prompt.load_shim("/model_B")
        self.assertIs(sys.dont_write_bytecode, original)
        self.assertIs(a, h2o_prompt.load_shim("/model_A"))
        self.set_code("model_B", "repaired")
        self.assertEqual(h2o_prompt.load_shim("/model_B").VISION_SLOT, "repaired")
        self.assertTrue(all(flag for _, flag in self.loads))

    def test_concurrent_same_pack_runs_once(self):
        self.set_code("model_A", "alpha")
        original = sys.dont_write_bytecode
        with ThreadPoolExecutor(max_workers=6) as pool:
            instances = list(pool.map(h2o_prompt.load_shim, ["/model_A", "/alias_A"] * 12))
        self.assertTrue(all(x is instances[0] for x in instances))
        self.assertEqual(len(self.loads), 1)
        self.assertIs(sys.dont_write_bytecode, original)

    def test_import_spec_is_required(self):
        with patch.object(h2o_prompt.importlib.util, "spec_from_file_location", return_value=None):
            with self.assertRaisesRegex(ImportError, "/missing/h2o_lightning_shim.py"):
                h2o_prompt.load_shim("/missing")

    def test_two_threads_different_packs_get_distinct_modules(self):
        self.set_code("model_A", "alpha")
        self.set_code("model_B", "beta")
        original = sys.dont_write_bytecode
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = tuple(pool.map(h2o_prompt.load_shim, ["/model_A", "/model_B"]))
        self.assertEqual((a.VISION_SLOT, b.VISION_SLOT), ("alpha", "beta"))
        self.assertEqual([flag for _, flag in self.loads], [True, True])
        self.assertIs(sys.dont_write_bytecode, original)


if __name__ == "__main__":
    unittest.main()
