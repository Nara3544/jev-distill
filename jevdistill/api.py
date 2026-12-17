"""Jev 風 API（POST /v1/systemone）の入出力変換。モデルに依存しない部分だけ。

リクエスト例:
{
  "model": "local-decider",
  "state": "受信メール: 明日10時の打ち合わせを30分後ろにずらせますか？",
  "questions": [
    {"id": "reply", "type": "noul", "question": "返信が必要か"},
    {"id": "kind", "type": "choice", "question": "種類は", "options": ["予定調整", "請求", "雑談"]},
    {"id": "urgency", "type": "score", "question": "急ぎ度", "min": 0, "max": 5}
  ]
}
Jev 本家の項目名はすべて確認できていないので、よく使われる別名も受け付ける。
"""
from __future__ import annotations

import math

from .schema import MAX_OPTIONS, NOUL_OPTIONS


class BadRequest(ValueError):
    pass


def _score_options(q: dict, i: int) -> tuple[list[str], list[float]]:
    """Validate alignment before converting score levels to model options."""
    if "levels" in q:
        levels = q["levels"]
        if not isinstance(levels, list) or not 2 <= len(levels) <= MAX_OPTIONS:
            raise BadRequest(f"questions[{i}]: score levels must be a list of 2–{MAX_OPTIONS} entries")
        options = [str(level) for level in levels]
        if len(set(options)) != len(options):
            raise BadRequest(f"questions[{i}]: score levels must have distinct labels")
        values = q.get("values", list(range(len(levels))))
        if not isinstance(values, list) or len(values) != len(levels):
            raise BadRequest(f"questions[{i}]: score values must have one entry per level")
        if any(isinstance(v, bool) for v in values):
            raise BadRequest(f"questions[{i}]: score values must be finite numbers")
        try:
            points = [float(v) for v in values]
        except (TypeError, ValueError, OverflowError):
            raise BadRequest(f"questions[{i}]: score values must be finite numbers") from None
        if not all(map(math.isfinite, points)):
            raise BadRequest(f"questions[{i}]: score values must be finite numbers")
        return options, points

    if "values" in q:
        raise BadRequest(f"questions[{i}]: explicit score values require levels")
    raw_lo, raw_hi = q.get("min", 0), q.get("max", 5)
    for v in (raw_lo, raw_hi):
        if type(v) is bool or (type(v) is float and not v.is_integer()):
            raise BadRequest(f"questions[{i}]: score min and max must be valid integers")
    try:
        lo, hi = int(raw_lo), int(raw_hi)
    except (TypeError, ValueError, OverflowError):
        raise BadRequest(f"questions[{i}]: score min and max must be valid integers") from None
    if hi <= lo:
        raise BadRequest(f"questions[{i}]: max must be > min")
    if hi - lo + 1 > MAX_OPTIONS:
        raise BadRequest(f"questions[{i}]: at most {MAX_OPTIONS} options")
    try:
        return [str(v) for v in range(lo, hi + 1)], [float(v) for v in range(lo, hi + 1)]
    except (ValueError, OverflowError):
        raise BadRequest(f"questions[{i}]: score range values must be finite numbers") from None


def to_records(body: dict) -> list[dict]:
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    state = body.get("state", "")
    if not isinstance(state, str):
        import json
        state = json.dumps(state, ensure_ascii=False)
    qs = body.get("questions")
    if not isinstance(qs, list) or not qs:
        raise BadRequest("questions must be a non-empty list")
    recs = []
    for i, q in enumerate(qs):
        if not isinstance(q, dict):
            raise BadRequest(f"questions[{i}] must be an object")
        qtype = str(q.get("type", "choice")).lower()
        text = q.get("question") or q.get("prompt") or q.get("text") or ""
        rec = {"id": str(q.get("id", i)), "type": qtype, "state": state, "question": str(text)}
        if qtype == "noul":
            rec["options"] = list(NOUL_OPTIONS)
        elif qtype == "choice":
            opts = q.get("options") or q.get("choices") or q.get("labels")
            if not isinstance(opts, list) or len(opts) < 2:
                raise BadRequest(f"questions[{i}]: choice needs 2+ options")
            rec["options"] = [str(o) for o in opts]
            if len(set(rec["options"])) != len(rec["options"]):
                raise BadRequest(f"questions[{i}]: choice options must have distinct labels")
        elif qtype == "score":
            rec["options"], rec["values"] = _score_options(q, i)
        else:
            raise BadRequest(f"questions[{i}]: unknown type {qtype!r}")
        if len(rec["options"]) > MAX_OPTIONS:
            raise BadRequest(f"questions[{i}]: at most {MAX_OPTIONS} options")
        recs.append(rec)
    return recs


def to_answer(rec: dict, probs: list[float] | None) -> dict:
    if probs is None:
        return {"id": rec["id"], "type": rec["type"], "error": "state too long"}
    if len(probs) != len(rec["options"]):
        raise ValueError("prediction length does not match the number of options")
    conf = max(probs)
    if rec["type"] == "noul":
        return {"id": rec["id"], "type": "noul", "probability": probs[1],
                "value": probs[1] >= 0.5, "confidence": conf}
    if rec["type"] == "score":
        ev = sum(p * v for p, v in zip(probs, rec["values"], strict=True))
        return {"id": rec["id"], "type": "score", "score": ev,
                "distribution": dict(zip(rec["options"], probs)), "confidence": conf}
    best = max(range(len(probs)), key=probs.__getitem__)
    return {"id": rec["id"], "type": "choice", "choice": rec["options"][best],
            "probabilities": dict(zip(rec["options"], probs)), "confidence": conf}
