"""評価指標（numpy のみ）。JEVal 論文と同じく choice と noul で ACC / ECE / Brier を出す。"""
from __future__ import annotations

import math

import numpy as np


def accuracy(probs: list[list[float]], golds: list[list[float]]) -> float:
    ok = [int(np.argmax(p) == np.argmax(g)) for p, g in zip(probs, golds)]
    return float(np.mean(ok)) if ok else float("nan")


def ece(probs, golds, n_bins: int = 15) -> float:
    """最上位の確率と、それが当たった割合のずれ（Expected Calibration Error）。"""
    conf = np.array([max(p) for p in probs], dtype=float)
    hit = np.array([int(np.argmax(p) == np.argmax(g)) for p, g in zip(probs, golds)], dtype=float)
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return float(total)


def brier_raw(probs, golds) -> float:
    vals = []
    for p, g in zip(probs, golds):
        p = np.asarray(p, float)
        oh = np.zeros_like(p)
        oh[int(np.argmax(g))] = 1.0
        vals.append(float(((p - oh) ** 2).sum()))
    return float(np.mean(vals)) if vals else float("nan")


def nll(probs, golds) -> float:
    vals = [-math.log(max(p[int(np.argmax(g))], 1e-12)) for p, g in zip(probs, golds)]
    return float(np.mean(vals)) if vals else float("nan")


def apply_temperature(logprobs: list[float], T: float) -> list[float]:
    x = np.asarray(logprobs, float) / T
    x = x - x.max()
    e = np.exp(x)
    return (e / e.sum()).tolist()


def fit_temperature(logprob_rows, golds, grid=None) -> float:
    """検証データで NLL が最小になる温度を探す（最上位の答えは変わらない）。"""
    grid = grid or [round(0.25 * 1.03 ** i, 4) for i in range(118)]  # 0.25〜約8、3%刻み
    best_T, best = 1.0, float("inf")
    for T in grid:
        v = nll([apply_temperature(lp, T) for lp in logprob_rows], golds)
        if v < best:
            best_T, best = T, v
    return best_T


def summarize(records: list[dict], preds: list[list[float]]) -> dict:
    """records は共通形式、preds は各問の確率。gold が無い問は除く。"""
    cn_p, cn_g, sc_err = [], [], []
    for r, p in zip(records, preds):
        if r.get("gold") is None:
            continue
        if r["type"] in ("choice", "noul"):
            cn_p.append(p)
            cn_g.append(r["gold"])
        elif r["type"] == "score" and r.get("values"):
            ev = float(np.dot(p, r["values"]))
            gv = r.get("gold_value", float(np.dot(r["gold"], r["values"])))
            sc_err.append(abs(ev - gv))
    return {
        "n_choice_noul": len(cn_p),
        "acc": accuracy(cn_p, cn_g),
        "ece": ece(cn_p, cn_g),
        "brier_raw": brier_raw(cn_p, cn_g),
        "nll": nll(cn_p, cn_g),
        "n_score": len(sc_err),
        "score_mae": float(np.mean(sc_err)) if sc_err else None,
    }
