"""SII-Decision-27B-Training-Data と JEVal の行を共通形式（schema.py）に直す（2026-12-17 追加）。

schema.normalize は options を文字列の並びと決め打ちしていたが、実データは次の形だった:
  SII:   options = [{"key": "A", "desc": "..."}], noul は [yes, no] の順（train_target も同じ順）
  JEVal: questions_json = {"q": {"type", "instructions", "criteria"}}, label_json = "opt_2" / 1 / 2
共通形式の noul は schema の決まりどおり options=["false","true"]（index1 が true）に並べ直し、
表示用の文（"no: ..." / "yes: ..."）を option_texts に入れる。encoder_inputs.py は option_texts があればそれを使う。
"""
from __future__ import annotations

import json
import re

from .schema import NOUL_OPTIONS, _normalize_probs, normalize

# エンコーダ型は記号1トークンの制約（schema.MAX_OPTIONS=62、LLM方式用）を受けない。clinc150 は 150 択
MAX_OPTIONS = 256

_SHORT_KEY = re.compile(r"^([A-Za-z]|\d{1,2}|opt_\d+)$")


def _norm(s: str) -> str:
    return re.sub(r"[\s_\-]+", " ", str(s)).strip().lower()


def option_text(key, desc) -> str:
    """選択肢1つの表示文。記号だけの key（A, 0, opt_1）は desc だけ、desc が無意味なら key だけ。"""
    key = "" if key is None else str(key)
    desc = "" if desc is None else str(desc)
    if desc.strip().lower() in ("", "null", "none"):
        return key.replace("_", " ")
    if not key or _SHORT_KEY.match(key) or _norm(key) == _norm(desc):
        return desc
    return f"{key.replace('_', ' ')}: {desc}"


def _noul_texts(yes_desc, no_desc):
    def t(word, d):
        d = "" if d is None else str(d).strip()
        return f"{word}: {d}" if d and d.lower() not in ("null", "none", word) else word
    return [t("no", no_desc), t("yes", yes_desc)]  # false, true の順


def sii_row(row: dict, idx) -> dict | None:
    """SII-Decision-27B-Training-Data の1行。options が文字列ならテスト用の旧形式として normalize に任せる。"""
    opts = row.get("options")
    if not opts or not isinstance(opts[0], dict):
        return normalize(dict(row), idx)
    qtype = row.get("type")
    keys = [o.get("key") for o in opts]
    descs = [o.get("desc") for o in opts]
    target = row.get("train_target")
    gold = row.get("gold_target")
    if target is not None and len(target) != len(opts):
        return None
    if gold is not None and len(gold) != len(opts):
        gold = None
    rec = {"id": str(row.get("id", idx)), "type": qtype, "state": str(row.get("state") or ""),
           "question": str(row.get("question") or ""), "source": row.get("source"),
           "group_id": row.get("group_id"), "values": None}
    if qtype == "noul":
        lk = [str(k).strip().lower() for k in keys]
        if sorted(lk) != ["no", "yes"]:
            return None
        iy, ino = lk.index("yes"), lk.index("no")
        perm = [ino, iy]  # 共通形式は [false(no), true(yes)]
        rec["options"] = list(NOUL_OPTIONS)
        rec["option_texts"] = _noul_texts(descs[iy], descs[ino])
    elif qtype in ("choice", "score"):
        if not (2 <= len(opts) <= MAX_OPTIONS):
            return None
        perm = list(range(len(opts)))
        rec["options"] = [option_text(k, d) for k, d in zip(keys, descs)]
        if qtype == "score":
            try:
                rec["values"] = [float(k) for k in keys]
            except (TypeError, ValueError):
                rec["values"] = [float(i) for i in range(len(opts))]
    else:
        return None
    rec["target"] = _normalize_probs([target[i] for i in perm]) if target is not None else None
    rec["gold"] = _normalize_probs([gold[i] for i in perm]) if gold is not None else None
    if qtype == "score" and row.get("gold_value") is not None:
        rec["gold_value"] = float(row["gold_value"])
    return rec


def jeval_row(row: dict, idx) -> dict | None:
    """JEVal の1行（questions_json / label_json）。古い形式の行は normalize に任せる。"""
    if "questions_json" not in row:
        return normalize(dict(row), idx)
    qs = json.loads(row["questions_json"])
    if len(qs) != 1:
        return None
    (qid, q), = qs.items()
    label = json.loads(row["label_json"])
    qtype = q.get("type") or row.get("question_type")
    rec = {"id": str(row.get("id", idx)), "type": qtype, "state": str(row.get("state") or ""),
           "question": str(q.get("instructions") or ""), "source": row.get("source"),
           "source_item_id": row.get("source_item_id"), "target": None, "values": None}
    crit = q.get("criteria")
    if qtype == "noul":
        crit = crit if isinstance(crit, dict) else {}
        rec["options"] = list(NOUL_OPTIONS)
        rec["option_texts"] = _noul_texts(crit.get("true"), crit.get("false"))
        if isinstance(label, bool):
            label = int(label)
        if isinstance(label, str) and label.strip().lower() in ("true", "false", "1", "0"):
            label = 1 if label.strip().lower() in ("true", "1") else 0
        if label not in (0, 1):
            return None
        rec["gold"] = [0.0, 1.0] if label == 1 else [1.0, 0.0]
    elif qtype == "choice":
        if not isinstance(crit, dict) or not (2 <= len(crit) <= MAX_OPTIONS):
            return None
        keys = list(crit.keys())
        rec["options"] = [option_text(k, v) for k, v in crit.items()]
        rec["option_keys"] = keys
        if str(label) not in keys:
            return None
        i = keys.index(str(label))
        rec["gold"] = [1.0 if j == i else 0.0 for j in range(len(keys))]
    elif qtype == "score":
        if not isinstance(crit, list) or not (2 <= len(crit) <= MAX_OPTIONS):
            return None
        rec["options"] = [str(c) for c in crit]
        rec["values"] = [float(i) for i in range(len(crit))]
        try:
            li = int(label)
        except (TypeError, ValueError):
            return None
        if not 0 <= li < len(crit):
            return None
        rec["gold"] = [1.0 if j == li else 0.0 for j in range(len(crit))]
        rec["gold_value"] = float(li)
    else:
        return None
    return rec
