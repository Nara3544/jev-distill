"""H2O 生徒（と元の H2O）を同じ条件で評価する部品。.venv-h2o で動かす。

- 文字の問い: 正答率・Brier・ECE・NLL（教師分布がある行は教師との KL と一致率も）を、元データ別にも出す。
- 画像の問い（data/screens の対照ペア）: 正答率・Brier・ECE・NLL に加えて
    pair_acc       … 対照ペアの両方に正解した割合（画像を読まずに当てることはできない）
    blind_acc      … 画像を同じ大きさの無地に差し替えたときの正答率（文字だけで当てられていないかの確認。低いほどよい）
    image_gain     … 全行に白紙対照がある場合だけ、同じ行での正答率差。欠けている場合は null。
    paired_image_gain … 白紙対照がある行だけで計算した正答率差（blind_n も併記）。
  を、未見のひな形（heldout_template）と未見の書体（font）に分けても出す。
- 速さ: 1問ごとの処理時間（前処理＋前向き計算。HTTP は含まない）を、毎回ちがう入力で測り、種類別の p50/p95 を出す。
- メモリ: プロセスの phys_footprint の区間最大値（jevdistill/memory.py）。
"""
from __future__ import annotations

import math
import os
import re
import statistics
import tempfile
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


def _metrics(ps, gs):
    """ps, gs: 確率と正解（同じ並び）。"""
    n = len(ps)
    if not n:
        return {"n": 0}
    acc = sum(1 for p, g in zip(ps, gs) if max(range(len(p)), key=p.__getitem__) == max(range(len(g)), key=g.__getitem__)) / n
    brier = sum(sum((a - b) ** 2 for a, b in zip(p, g)) for p, g in zip(ps, gs)) / n
    nll = -sum(math.log(max(sum(a * b for a, b in zip(p, g)), 1e-12)) for p, g in zip(ps, gs)) / n
    # ECE（最大確率の 15 区分）
    bins = defaultdict(list)
    for p, g in zip(ps, gs):
        k = max(range(len(p)), key=p.__getitem__)
        conf = p[k]
        bins[min(int(conf * 15), 14)].append((conf, 1.0 if g[k] == max(g) else 0.0))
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


def run(student, rows, max_tokens=None, blank_dir=None, log_every=0):
    """各行を予測する。返す: 行ごとの dict（p は行の並び、gold/target も行の並び）。"""
    out = []
    for i, row in enumerate(rows):
        t0 = time.perf_counter()
        prep = student.prepare(row)
        if max_tokens and prep["n_tokens"] > max_tokens:
            out.append({"row": row, "skipped": "too_long", "n_tokens": prep["n_tokens"]})
            continue
        p = student.predict(prep)
        dt = (time.perf_counter() - t0) * 1000
        rec = {"row": row, "p": unpermute(p, prep["perm"]), "ms": dt, "n_tokens": prep["n_tokens"],
               "bucket": bucket(row, prep["n_tokens"])}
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

    with Image.open(resolve(path)) as im:
        w, h = im.size
    os.makedirs(blank_dir, exist_ok=True)
    dst = os.path.join(blank_dir, f"blank_{w}x{h}.png")
    if not os.path.exists(dst):
        # Atomically publish complete bytes; a successful cache hit never sees
        # an interrupted writer's half-PNG. The CLI supplies a fresh directory.
        with tempfile.NamedTemporaryFile(dir=blank_dir, suffix=".png", delete=False) as f:
            tmp = f.name
        try:
            Image.new("RGB", (w, h), (255, 255, 255)).save(tmp)
            os.replace(tmp, dst)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return dst


def summarize(recs):
    done = [r for r in recs if "p" in r]
    res = {"n": len(recs), "n_scored": len(done), "n_skipped": len(recs) - len(done)}
    gold = [(r["p"], r["row"]["gold"]) for r in done if r["row"].get("gold") is not None]
    res.update({k: v for k, v in _metrics([p for p, _ in gold], [g for _, g in gold]).items() if k != "n"})
    tgt = [(r["p"], r["row"]["target"]) for r in done if r["row"].get("target") is not None]
    if tgt:
        res["teacher_kl"] = sum(_kl(t, p) for p, t in tgt) / len(tgt)
        res["teacher_agree"] = sum(1 for p, t in tgt if max(range(len(p)), key=p.__getitem__) == max(range(len(t)), key=t.__getitem__)) / len(tgt)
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


def summarize_images(recs):
    """画像の対照ペアの指標。"""
    done = [r for r in recs if "p" in r and r["row"].get("images")]
    res = summarize(done)

    def correct(p, g):
        return max(range(len(p)), key=p.__getitem__) == max(range(len(g)), key=g.__getitem__)

    def block(rs):
        out = _metrics([r["p"] for r in rs], [r["row"]["gold"] for r in rs])
        pairs = defaultdict(list)
        for r in rs:
            pairs[r["row"]["pair_id"]].append(correct(r["p"], r["row"]["gold"]))
        full = [v for v in pairs.values() if len(v) == 2]
        out["pairs"] = len(full)
        out["pair_acc"] = sum(all(v) for v in full) / len(full) if full else None
        bl = [r for r in rs if "p_blind" in r]
        out["blind_n"] = len(bl)
        if bl:
            out["blind_acc"] = sum(correct(r["p_blind"], r["row"]["gold"]) for r in bl) / len(bl)
            out["image_acc_on_blind_rows"] = sum(correct(r["p"], r["row"]["gold"]) for r in bl) / len(bl)
            out["paired_image_gain"] = out["image_acc_on_blind_rows"] - out["blind_acc"]
        # image_gain describes this entire block. Incomplete controls don't
        # measure that quantity; expose the paired-subset metric separately.
        out["image_gain"] = out.get("paired_image_gain") if bl and len(bl) == len(rs) else None
        return out

    res["image"] = block(done)
    res["image_seen_templates"] = block([r for r in done if not r["row"].get("heldout_template")])
    res["image_heldout_templates"] = block([r for r in done if r["row"].get("heldout_template")])
    res["image_heldout_font"] = block([r for r in done if r["row"].get("font", "train_fonts") != "train_fonts"])
    return res


# ---------------------------------------------------------------- 採用の判定
GATE = {
    # 画像: 1つでも元の H2O より悪ければ採用しない（許す幅）
    "image_acc_drop": 0.01, "image_pair_acc_drop": 0.0, "image_ece_rise": 0.01, "image_nll_rise": 0.02,
    "heldout_acc_drop": 0.02,
    # 速さとメモリ
    "latency_p95_ratio": 1.05, "memory_gb_rise": 0.3,
    # 文字: 一般の判断が落ちていないこと
    "text_acc_drop": 0.005, "text_ece_rise": 0.01,
}


def gate(base: dict, cand: dict, g=GATE):
    """元の H2O（base）と候補（cand）の評価結果を比べ、採用してよいか。理由を全部返す。"""
    bad, good = [], []

    def cmp(name, b, c, worse_if, tol):
        if b is None or c is None:
            return
        d = c - b
        if (worse_if == "lower" and d < -tol) or (worse_if == "higher" and d > tol):
            bad.append(f"{name}: {b:.4f} → {c:.4f}")
        elif (worse_if == "lower" and d > 0) or (worse_if == "higher" and d < 0):
            good.append(f"{name}: {b:.4f} → {c:.4f}")

    bi, ci = base.get("screens", {}), cand.get("screens", {})
    for key, tag in (("image", ""), ("image_heldout_templates", "未見ひな形 "), ("image_heldout_font", "未見書体 ")):
        b, c = bi.get(key, {}), ci.get(key, {})
        cmp(tag + "画像 正答率", b.get("acc"), c.get("acc"), "lower", g["heldout_acc_drop"] if tag else g["image_acc_drop"])
        cmp(tag + "画像 ペア正答率", b.get("pair_acc"), c.get("pair_acc"), "lower", g["image_pair_acc_drop"] if not tag else g["heldout_acc_drop"])
        cmp(tag + "画像 ECE", b.get("ece"), c.get("ece"), "higher", g["image_ece_rise"])
        cmp(tag + "画像 NLL", b.get("nll"), c.get("nll"), "higher", g["image_nll_rise"])
    for name in ("val", "jeval", "ja"):
        b, c = base.get(name, {}), cand.get(name, {})
        cmp(f"{name} 正答率", b.get("acc"), c.get("acc"), "lower", g["text_acc_drop"])
        cmp(f"{name} ECE", b.get("ece"), c.get("ece"), "higher", g["text_ece_rise"])
    b, c = base.get("val_kl", {}), cand.get("val_kl", {})
    cmp("val_kl 教師KL", b.get("teacher_kl"), c.get("teacher_kl"), "higher", 0.0)
    for k, bl in (base.get("latency_all", {}) or {}).items():
        cl = (cand.get("latency_all", {}) or {}).get(k)
        if cl and bl.get("p95") and cl.get("p95") and cl["p95"] > bl["p95"] * g["latency_p95_ratio"]:
            bad.append(f"速さ {k} p95: {bl['p95']:.0f}ms → {cl['p95']:.0f}ms")
    bm, cm = base.get("memory", {}).get("phys_footprint_peak_gb"), cand.get("memory", {}).get("phys_footprint_peak_gb")
    if bm and cm and cm > bm + g["memory_gb_rise"]:
        bad.append(f"メモリ: {bm:.2f}GB → {cm:.2f}GB")
    return {"adopt": not bad, "worse": bad, "better": good, "tolerances": g}
