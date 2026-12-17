"""H2O-Lightning-4B の問いの組み立て（本番の shim と同じ文字列を作る）。mlx も torch も import しない。

本番は models/h2o-lightning-4b-8bit/h2o_lightning_shim.py（H2O 公式、無改変）が
  system + "record: …\\nquestion: …\\noptions:\\nA) 名前: 説明" + "Answer:"
を組み立て、"Answer:" の次の1トークン（" A", " B", …）の確率を読む。
学習でも評価でも、この shim の関数をそのまま呼んで同じ文字列を作る（自前で書き直すと本番とずれるため）。

- shim は読むだけ。import 時に __pycache__ をモデルのフォルダへ書かないようにする（元の重みのフォルダを変えない）。
- 共通形式の行（data/*.jsonl）→ shim の問い（questions の1件）への変換もここに置く。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "models", "h2o-lightning-4b-8bit")

_SHIMS = {}
_SHIM_LOCK = threading.RLock()


def load_shim(model_dir: str = DEFAULT_MODEL):
    """Load the standalone prompt shim belonging to this model directory only."""
    path = os.path.realpath(os.path.join(model_dir, "h2o_lightning_shim.py"))
    # Protect concurrent calls here from changing the shared bytecode switch in
    # opposite order; no sys.path changes, arbitrary sibling import rewriting, or
    # caching a module that failed to import. Use one version per path/process.
    with _SHIM_LOCK:
        if path in _SHIMS:
            return _SHIMS[path]
        key = "h2o_lightning_shim_ro_" + hashlib.sha256(os.fsencode(path)).hexdigest()
        spec = importlib.util.spec_from_file_location(key, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"could not load H2O prompt shim: {path}")
        mod = importlib.util.module_from_spec(spec)
        old = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.dont_write_bytecode = old
        _SHIMS[path] = mod
        return mod


class H2OPrompt:
    """serve_config.json の設定で、本番と同じ問いの文字列とラベルを作る。"""

    def __init__(self, model_dir: str = DEFAULT_MODEL):
        self.model_dir = model_dir
        self.shim = load_shim(model_dir)
        with open(os.path.join(model_dir, "serve_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["_config_dir"] = model_dir
        # 環境変数の SHIM_* で温度などが変わらないよう、空の env で読む
        self.contract = self.shim.Contract(cfg, env={})
        self.cfg = cfg
        self.temperature = dict(self.contract.temperature_by_type)  # one-way の温度（本番の既定）
        self.image_temperature = float(self.contract.image_temperature)
        self.vision_slot = self.shim.VISION_SLOT

    # ---- 文字列
    def state_text(self, state) -> str:
        return self.shim.render_state(state, self.contract.state_compact)

    def text_prompt(self, state, q: dict):
        """(prompt, names, labels)。画像なしの問い。"""
        text, names, _descs, labels = self.contract.question_prompt(self.state_text(state), q)
        return text, names, labels

    def image_prompt(self, state, q: dict, n_images: int):
        """(prompt, names, labels)。画像 n 枚の問い。本番の facade と同じく、user の先頭に画像の枠を置いた文字列。"""
        _msgs, text, names, _descs, labels = self.contract.image_prompt(self.state_text(state), q, ["x"] * n_images)
        return text, names, labels

    def temperature_for(self, typ: str, has_image: bool) -> float:
        return self.image_temperature if has_image else float(self.temperature[typ])

    # ---- ラベルのトークン（shim の起動時の確かめ方と同じ: prompt + " " + label の最後の1トークン）
    def label_token_ids(self, encode) -> dict:
        n = len(self.contract.labels)
        probe = {"type": "choice", "instructions": "Which?", "criteria": {f"o{i}": f"d{i}" for i in range(n)}}
        text = self.contract.question_prompt(self.state_text({"x": 1}), probe)[0]
        base = encode(text)
        ids, bad = {}, []
        for label in self.contract.labels:
            full = encode(text + " " + label)
            if len(full) != len(base) + 1 or full[: len(base)] != base:
                bad.append(label)
            else:
                ids[label] = full[-1]
        if bad or len(set(ids.values())) != len(ids):
            raise ValueError(f"ラベルが1トークンになっていない: {bad[:8]}")
        return ids


# ---------------------------------------------------------------- 共通形式の行 → shim の問い
def row_to_question(row: dict) -> tuple[dict, list[int]]:
    """(shim の問い, perm)。perm[i] は shim の i 番目の選択肢が row の何番目か。

    - choice: 名前は option_keys（JEVal）か opt_1, opt_2, …、説明は選択肢の文。
    - noul: shim は常に [true, false] の順。行は ['false', 'true'] の順のことが多いので並べ替える。
      option_texts（"no: …", "yes: …"）があれば説明に使う。
    - score: criteria は段階の文の並び（順序つき）。
    """
    typ = row["type"]
    instr = row.get("question") or ""
    opts = list(row.get("options") or [])
    if typ == "noul":
        lower = [str(o).strip().lower() for o in opts]
        if set(lower) != {"true", "false"} and set(lower) != {"yes", "no"}:
            raise ValueError(f"noul の選択肢が true/false でない: {opts}")
        it = 0 if lower[0] in ("true", "yes") else 1
        perm = [it, 1 - it]
        crit = {}
        texts = row.get("option_texts")
        if texts and len(texts) == 2:
            def strip(s):
                s = str(s)
                return s.split(":", 1)[1].strip() if ":" in s[:6] else s
            crit = {"true": strip(texts[perm[0]]), "false": strip(texts[perm[1]])}
        q = {"type": "noul", "instructions": instr}
        if crit:
            q["criteria"] = crit
        return q, perm
    if typ == "score":
        return {"type": "score", "instructions": instr, "criteria": [str(o) for o in opts]}, list(range(len(opts)))
    keys = row.get("option_keys") or [f"opt_{i + 1}" for i in range(len(opts))]
    if len(set(keys)) != len(keys):
        keys = [f"opt_{i + 1}" for i in range(len(opts))]
    return {"type": "choice", "instructions": instr, "criteria": {k: str(o) for k, o in zip(keys, opts)}}, list(range(len(opts)))


def permute(vec, perm):
    """row の順の確率 → shim の順。"""
    return None if vec is None else [float(vec[j]) for j in perm]


def unpermute(vec, perm):
    """shim の順の確率 → row の順。"""
    out = [0.0] * len(perm)
    for i, j in enumerate(perm):
        out[j] = float(vec[i])
    return out
