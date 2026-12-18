"""H2O 生徒（と元の H2O）を同じ条件で評価する部品。.venv-h2o で動かす。

- 文字の問い: 正答率・Brier・ECE・NLL（教師分布がある行は教師との KL と一致率も）を、元データ別にも出す。
- 画像の問い（data/screens の対照ペア）: 正答率・Brier・ECE・NLL に加えて
    pair_acc       … 対照ペアの両方に正解した割合（画像を読まずに当てることはできない）
    blind_acc      … 画像を同じ大きさの無地に差し替えたときの正答率（文字だけで当てられていないかの確認。低いほどよい）
    image_gain     … acc - blind_acc（画像を読んだことで上がった分）
  を、未見のひな形（heldout_template）と未見の書体（font）に分けても出す。
- 速さ: 1問ごとの処理時間（前処理＋前向き計算。HTTP は含まない）を、毎回ちがう入力で測り、種類別の p50/p95 を出す。
- メモリ: プロセスの phys_footprint の区間最大値（jevdistill/memory.py）。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
import time
from collections import defaultdict

from .h2o_prompt import unpermute

_JA = re.compile(r"[぀-ヿ]")


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def correct(p, g):
    """正誤の唯一の規則。予測の最大が1つだけで、その位置が正解の最大（同率ならそのどれか）なら正解。

    予測が同率（例: [0.5, 0.5]）のときは誤答にする。先頭の選択肢に寄せて正解扱いにしない。
    """
    top = max(p)
    hits = [i for i, x in enumerate(p) if x == top]
    return len(hits) == 1 and g[hits[0]] == max(g)


def _metrics(ps, gs):
    """ps, gs: 確率と正解（同じ並び）。正誤は correct()、NLL は -Σ g/Σg · log p（学習の CE と同じ）。"""
    n = len(ps)
    if not n:
        return {"n": 0}
    acc = sum(1 for p, g in zip(ps, gs) if correct(p, g)) / n
    brier = sum(sum((a - b) ** 2 for a, b in zip(p, g)) for p, g in zip(ps, gs)) / n
    nll = -sum(sum(b / sum(g) * math.log(max(a, 1e-12)) for a, b in zip(p, g)) for p, g in zip(ps, gs)) / n
    # ECE（最大確率の 15 区分）。結果は correct() と同じ規則
    bins = defaultdict(list)
    for p, g in zip(ps, gs):
        conf = max(p)
        bins[min(int(conf * 15), 14)].append((conf, 1.0 if correct(p, g) else 0.0))
    ece = sum(len(v) / n * abs(sum(c for c, _ in v) / len(v) - sum(o for _, o in v) / len(v)) for v in bins.values())
    return {"n": n, "acc": acc, "brier": brier, "nll": nll, "ece": ece}


def _kl(t, p):
    s = sum(t)
    return sum((a / s) * (math.log(max(a / s, 1e-12)) - math.log(max(b, 1e-12))) for a, b in zip(t, p) if a > 0)


def bucket(row, n_tokens):
    if row.get("images"):
        return "image"
    if _JA.search(row.get("state", "") + str(row.get("question", ""))):
        return "ja"
    if n_tokens < 256:
        return "text_short"
    if n_tokens < 1024:
        return "text_mid"
    return "text_long"


def input_fingerprint(prep):
    """モデルに実際に渡した入力の記録: shim の候補名（shim の順）、ラベルのトークン、トークン列の指紋。"""
    return {"names": list(prep["names"]) if prep.get("names") is not None else None,
            "labels": [int(x) for x in prep["label_key"]] if prep.get("label_key") is not None else None,
            "prompt": hashlib.sha256(json.dumps([int(x) for x in prep["ids"]]).encode()).hexdigest()}


def run(student, rows, max_tokens=None, blank_dir=None, log_every=0, repeat_cache=False):
    """各行を予測する。返す: 行ごとの dict（p は行の並び、gold/target も行の並び）。

    names / labels / prompt（input_fingerprint）も残す。比較ゲートが、基準と候補で同じ入力だったかを確かめる。"""
    out = []
    for i, row in enumerate(rows):
        t0 = time.perf_counter()
        prep = student.prepare(row)
        if max_tokens and prep["n_tokens"] > max_tokens:
            out.append({"row": row, "skipped": "too_long", "n_tokens": prep["n_tokens"], **input_fingerprint(prep)})
            continue
        p = student.predict(prep, use_vision_cache=True) if repeat_cache else student.predict(prep)
        dt = (time.perf_counter() - t0) * 1000
        rec = {"row": row, "p": unpermute(p, prep["perm"]), "ms": dt, "n_tokens": prep["n_tokens"],
               "bucket": bucket(row, prep["n_tokens"]), **input_fingerprint(prep)}
        if row.get("images") and blank_dir:
            rb = dict(row, images=[blank_like(x, blank_dir) for x in row["images"]])
            pb = student.predict(student.prepare(rb))
            rec["p_blind"] = unpermute(pb, prep["perm"])
        out.append(rec)
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)
    return out


def blank_like(path, blank_dir):
    from PIL import Image

    from .h2o_student import resolve

    im = Image.open(resolve(path))
    w, h = im.size
    os.makedirs(blank_dir, exist_ok=True)
    dst = os.path.join(blank_dir, f"blank_{w}x{h}.png")
    if not os.path.exists(dst):
        Image.new("RGB", (w, h), (255, 255, 255)).save(dst)
    return dst


def summarize(recs):
    done = [r for r in recs if "p" in r]
    res = {"n": len(recs), "n_scored": len(done), "n_skipped": len(recs) - len(done)}
    gold = [(r["p"], r["row"]["gold"]) for r in done if r["row"].get("gold") is not None]
    res.update({k: v for k, v in _metrics([p for p, _ in gold], [g for _, g in gold]).items() if k != "n"})
    tgt = [(r["p"], r["row"]["target"]) for r in done if r["row"].get("target") is not None]
    if tgt:
        res["teacher_kl"] = sum(_kl(t, p) for p, t in tgt) / len(tgt)
        res["teacher_agree"] = sum(1 for p, t in tgt if correct(p, t)) / len(tgt)
    by = defaultdict(list)
    for r in done:
        if r["row"].get("gold") is not None:
            by[r["row"].get("source") or r["row"].get("template") or "?"].append(r)
    res["by_source"] = {k: _metrics([r["p"] for r in v], [r["row"]["gold"] for r in v]) for k, v in sorted(by.items())}
    lat = defaultdict(list)
    for r in done:
        lat[r["bucket"]].append(r["ms"])
    res["latency_ms"] = {k: {"n": len(v), "p50": pct(v, 0.5), "p95": pct(v, 0.95)} for k, v in sorted(lat.items())}
    toks = [r["n_tokens"] for r in done]
    res["tokens_p50"] = statistics.median(toks) if toks else None
    return res


def image_block(rs):
    """画像の行（rec: p, row.gold, row.pair_id, p_blind は任意）の指標。比較ゲートも同じ関数で計算し直す。"""
    out = _metrics([r["p"] for r in rs], [r["row"]["gold"] for r in rs])
    pairs = defaultdict(list)
    for r in rs:
        pairs[r["row"]["pair_id"]].append(correct(r["p"], r["row"]["gold"]))
    full = [v for v in pairs.values() if len(v) == 2]
    out["pairs"] = len(full)
    out["pair_acc"] = sum(all(v) for v in full) / len(full) if full else None
    bl = [r for r in rs if r.get("p_blind") is not None]
    if bl:
        out["blind_acc"] = sum(correct(r["p_blind"], r["row"]["gold"]) for r in bl) / len(bl)
        out["image_gain"] = out["acc"] - out["blind_acc"]
    return out


IMAGE_BLOCKS = {
    "image": lambda row: True,
    "image_seen_templates": lambda row: not row.get("heldout_template"),
    "image_heldout_templates": lambda row: bool(row.get("heldout_template")),
    "image_heldout_font": lambda row: row.get("font", "train_fonts") != "train_fonts",
}


def summarize_images(recs):
    """画像の対照ペアの指標。"""
    done = [r for r in recs if "p" in r and r["row"].get("images")]
    res = summarize(done)
    for name, keep in IMAGE_BLOCKS.items():
        res[name] = image_block([r for r in done if keep(r["row"])])
    return res


# ---------------------------------------------------------------- 採用の判定
from .comparison import gate
