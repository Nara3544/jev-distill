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

from .schema import MAX_OPTIONS, NOUL_OPTIONS


class BadRequest(ValueError):
    pass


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
        elif qtype == "score":
            if q.get("levels"):
                rec["options"] = [str(x) for x in q["levels"]]
                rec["values"] = [float(v) for v in q.get("values", range(len(q["levels"])))]
            else:
                lo, hi = int(q.get("min", 0)), int(q.get("max", 5))
                if hi <= lo:
                    raise BadRequest(f"questions[{i}]: max must be > min")
                rec["options"] = [str(v) for v in range(lo, hi + 1)]
                rec["values"] = [float(v) for v in range(lo, hi + 1)]
        else:
            raise BadRequest(f"questions[{i}]: unknown type {qtype!r}")
        if len(rec["options"]) > MAX_OPTIONS:
            raise BadRequest(f"questions[{i}]: at most {MAX_OPTIONS} options")
        recs.append(rec)
    return recs


def to_answer(rec: dict, probs: list[float] | None) -> dict:
    if probs is None:
        return {"id": rec["id"], "type": rec["type"], "error": "state too long"}
    conf = max(probs)
    if rec["type"] == "noul":
        return {"id": rec["id"], "type": "noul", "probability": probs[1],
                "value": probs[1] >= 0.5, "confidence": conf}
    if rec["type"] == "score":
        ev = sum(p * v for p, v in zip(probs, rec["values"]))
        return {"id": rec["id"], "type": "score", "score": ev,
                "distribution": dict(zip(rec["options"], probs)), "confidence": conf}
    best = max(range(len(probs)), key=probs.__getitem__)
    return {"id": rec["id"], "type": "choice", "choice": rec["options"][best],
            "probabilities": dict(zip(rec["options"], probs)), "confidence": conf}
