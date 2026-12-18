"""意思決定レコードの共通形式と、各データセットからの変換。

共通形式（JSONL 1行 = 1問）:
  id        : str
  type      : "choice" | "noul" | "score"
  state     : str   判断の材料になる状況テキスト
  question  : str   問い
  options   : list[str]  選択肢（noul は ["false","true"] に固定）
  target    : list[float] | None  教師の確率分布（学習用）
  gold      : list[float] | None  正解（one-hot か柔らかいラベル。評価用）
  values    : list[float] | None  score 用の各選択肢の数値
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable

NOUL_OPTIONS = ["false", "true"]

# ラベル。"(" の直後に1トークンで出るものだけを使う（readout.py で検査する）
LABELS = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + \
         [chr(c) for c in range(ord("a"), ord("z") + 1)] + \
         [str(d) for d in range(10)]
MAX_OPTIONS = len(LABELS)  # 62


def _first(row: dict, keys: Iterable[str], default=None):
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return default


def _as_list(x: Any):
    if x is None:
        return None
    if isinstance(x, str):
        x = x.strip()
        if x.startswith("["):
            try:
                return json.loads(x)
            except json.JSONDecodeError:
                return None
        return None
    return list(x)


def _normalize_probs(p):
    if p is None:
        return None
    p = [max(0.0, float(v)) for v in p]
    s = sum(p)
    if s <= 0:
        return None
    return [v / s for v in p]


def _gold_from(row: dict, options: list[str]):
    g = _first(row, ["gold_target", "gold", "answer_probs", "label_probs"])
    gl = _as_list(g)
    if gl is not None and len(gl) == len(options) and all(isinstance(v, (int, float)) for v in gl):
        return _normalize_probs(gl)
    a = _first(row, ["answer_index", "label", "answer", "gold_index", "correct"])
    if isinstance(a, bool):
        a = int(a)
    if isinstance(a, int) and 0 <= a < len(options):
        return [1.0 if i == a else 0.0 for i in range(len(options))]
    if isinstance(a, str):
        s = a.strip()
        if s in options:
            i = options.index(s)
            return [1.0 if j == i else 0.0 for j in range(len(options))]
        if len(s) == 1 and s in LABELS[: len(options)]:
            i = LABELS.index(s)
            return [1.0 if j == i else 0.0 for j in range(len(options))]
        if s.lower() in ("true", "yes") and options == NOUL_OPTIONS:
            return [0.0, 1.0]
        if s.lower() in ("false", "no") and options == NOUL_OPTIONS:
            return [1.0, 0.0]
    return None


def normalize(row: dict, idx: int | str = 0) -> dict | None:
    """どのデータセットの行でも共通形式に直す。直せなければ None。"""
    qtype = str(_first(row, ["type", "kind", "question_type"], "choice")).lower()
    if qtype not in ("choice", "noul", "score"):
        return None
    state = _first(row, ["state", "context", "input"], "") or ""
    question = _first(row, ["question", "prompt", "query"], "") or ""
    if qtype == "noul":
        options = list(NOUL_OPTIONS)
    else:
        options = _as_list(_first(row, ["options", "choices", "labels"]))
        if not options:
            return None
        options = [str(o) for o in options]
    if len(options) < 2 or len(options) > MAX_OPTIONS:
        return None
    target = _as_list(_first(row, ["train_target", "teacher_target", "target"]))
    target = _normalize_probs(target) if target and len(target) == len(options) else None
    values = _as_list(_first(row, ["score_values", "values"]))
    if qtype == "score" and not values:
        values = [float(i) for i in range(len(options))]
    rec = {
        "id": str(_first(row, ["id", "uid", "source_item_id"], idx)),
        "type": qtype,
        "state": str(state),
        "question": str(question),
        "options": options,
        "target": target,
        "gold": _gold_from(row, options),
        "values": [float(v) for v in values] if values else None,
        "source": _first(row, ["source", "dataset"], None),
        # 問題族の分割（jevdistill/grouping.py）に使う。無ければ None
        "group_id": _first(row, ["group_id"], None),
    }
    gv = _first(row, ["gold_value"])
    if gv is not None:
        rec["gold_value"] = float(gv)
    return rec


_ws = re.compile(r"\s+")


def content_key(rec: dict) -> str:
    """重複・混入チェック用のキー（空白と大文字小文字を無視）。"""
    t = _ws.sub(" ", (rec["state"] + "\n" + rec["question"]).lower()).strip()
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def read_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str, rows: Iterable[dict]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
