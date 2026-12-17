"""LLM ではない「エンコーダ型」意思決定モデルの入力づくり（torch 不要）。

Laya（ModernBERT / mmBERT エンコーダ + 判断ヘッド）と同じ考え方:
  [CLS] 種類と問い [SEP] [M] 選択肢1 [M] 選択肢2 ... [SEP] 状況 [SEP]
各選択肢の前の目印トークン [M]（トークナイザの mask トークン）の位置の隠れ状態から
その選択肢の点数を出し、問いの中で softmax する。文章は1語も生成しない。
全選択肢を1回の順伝播で同時に採点する。

選択肢を状況より前に置くので、長すぎるときは状況の末尾だけが切れる。
"""
from __future__ import annotations

TYPE_TAG = {"choice": "[choice]", "noul": "[yes/no]", "score": "[score]"}
NOUL_TEXT = ["no", "yes"]  # schema の ["false","true"] と同じ順


def _special(tok, names):
    for n in names:
        v = getattr(tok, n, None)
        if v is not None:
            return v
    return None


def build_encoder_inputs(rec: dict, tok, max_len: int = 2048, opt_max_tokens: int = 48):
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    mask_id = _special(tok, ["mask_token_id"])
    if mask_id is None:
        raise ValueError("tokenizer has no mask token; pick an encoder (BERT-style) model")
    cls_id = _special(tok, ["cls_token_id", "bos_token_id"])
    sep_id = _special(tok, ["sep_token_id", "eos_token_id"])

    head = ([cls_id] if cls_id is not None else []) + \
        enc(f"{TYPE_TAG[rec['type']]} {rec.get('question', '').strip()}")
    if sep_id is not None:
        head.append(sep_id)
    # option_texts（convert.py が付ける表示用の文）があればそれを使う。noul は [false, true] の順
    opts = rec.get("option_texts") or (NOUL_TEXT if rec["type"] == "noul" else rec["options"])
    body, markers = [], []
    for o in opts:
        markers.append(len(head) + len(body))
        body += [mask_id] + enc(str(o))[:opt_max_tokens]
    if sep_id is not None:
        body.append(sep_id)
    fixed = len(head) + len(body) + (1 if sep_id is not None else 0)
    budget = max_len - fixed
    if budget < 0:
        return None  # 選択肢だけで入りきらない
    state = enc("State: " + rec.get("state", "").strip())[:budget] if rec.get("state") else []
    ids = head + body + state + ([sep_id] if sep_id is not None else [])
    return {"input_ids": ids, "markers": markers, "n_options": len(opts),
            "truncated": bool(rec.get("state")) and len(enc("State: " + rec["state"].strip())) > budget}
