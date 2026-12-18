"""学習中の best 候補の選び方と、再開時のデータの指紋。mlx を使わない（オフラインで試せる）。

best の選び方（#4）:
  1. 8bit の基準（step 0、LoRA の B=0 ＝元の H2O）と候補を、dev の **同じ行** で比べる。
  2. 必須の区分（text / text_ja / image）が、基準の dev に無ければ best は出さず保留（警告だけ）。
     候補に欠けていても best にしない。
  3. 区分ごとの正答率（文字、日本語を含む文字、画像の各問）と、画像の **ペア正答率** が、
     基準より（tol を超えて）下がる候補は best にしない。
  4. 条件を通った候補の中だけで、教師 KL ＋ 画像 NLL の小さい方を best にする。
  JEVal や最終評価（eval_h2o_student.py の評価セット）はここでは使わない。
正誤・教師 KL・NLL は評価（jevdistill/h2o_eval.py）と同じ関数で数える:
  正誤は h2o_eval.correct（予測の同率は誤答）、NLL は -Σ g/Σg · log p（学習の CE と同じ。one-hot なら -log p(正解)）。
"""
from __future__ import annotations

import hashlib
import json
import math
import re

from .h2o_eval import _kl, correct

_JA = re.compile(r"[぀-ヿ]")


def _nll(p, g):
    """評価の NLL（h2o_eval._metrics）と同じ式。軟ラベルでも学習の CE と一致する。"""
    s = sum(g)
    return -sum(b / s * math.log(max(a, 1e-12)) for a, b in zip(p, g))


def category(row) -> str:
    if row.get("images"):
        return "image"
    txt = str(row.get("state", "")) + str(row.get("question", "")) + json.dumps(row.get("q", ""), ensure_ascii=False)
    return "text_ja" if _JA.search(txt) else "text"


def dev_metrics(recs) -> dict:
    """recs: h2o_eval.run の戻り（p と row を持つ dict）。区分ごとの行別の正誤と、指標を返す。"""
    per = {}
    kl, nll_img = [], []
    for r in recs:
        if "p" not in r or r["row"].get("gold") is None:
            continue
        row, p = r["row"], r["p"]
        cat = category(row)
        per.setdefault(cat, {})[row["id"]] = correct(p, row["gold"])
        t = row.get("target")
        if t is not None:
            kl.append(_kl(t, p))
        if cat == "image":
            nll_img.append(_nll(p, row["gold"]))
    pairs = {}
    for r in recs:
        if "p" in r and r["row"].get("images") and r["row"].get("pair_id"):
            pairs.setdefault(r["row"]["pair_id"], []).append(per["image"][r["row"]["id"]])
    out = {"correct": per,
           "acc": {c: sum(v.values()) / len(v) for c, v in per.items() if v},
           "pairs": {k: all(v) for k, v in pairs.items() if len(v) == 2},
           "text_kl": sum(kl) / len(kl) if kl else None,
           "img_nll": sum(nll_img) / len(nll_img) if nll_img else None}
    out["pair_acc"] = (sum(out["pairs"].values()) / len(out["pairs"])) if out["pairs"] else None
    return out


REQUIRED = ("text", "text_ja", "image")


def missing_required(base: dict, required=REQUIRED) -> list[str]:
    """基準（dev）に行が無い必須区分。1つでもあれば best は出さず保留にする。"""
    return [c for c in required if not base["correct"].get(c)]


def eligible(base: dict, cand: dict, tol: float = 0.0, required=REQUIRED) -> tuple[bool, list[str]]:
    """候補を best にしてよいか。(可否, 理由)。base と cand は dev_metrics の戻り。
    基準の dev に必須区分（text / text_ja / image）が欠けていたら、どの候補も best にしない（保留）。"""
    why = [f"{c}: 基準の dev に行がない（best は保留）" for c in missing_required(base, required)]
    for cat, bc in base["correct"].items():
        cc = cand["correct"].get(cat)
        if not cc:
            why.append(f"{cat}: 候補に行がない")
            continue
        if set(cc) != set(bc):
            why.append(f"{cat}: 基準と行が違う（{len(bc)} 対 {len(cc)}）")
            continue
        b, c = sum(bc.values()) / len(bc), sum(cc.values()) / len(cc)
        if c < b - tol:
            why.append(f"{cat} 正答率 {b:.4f} → {c:.4f}")
    if base["pairs"]:
        if set(cand["pairs"]) != set(base["pairs"]):
            why.append("image: ペアの組が基準と違う")
        elif cand["pair_acc"] < base["pair_acc"] - tol:
            why.append(f"image ペア正答率 {base['pair_acc']:.4f} → {cand['pair_acc']:.4f}")
    return (not why), why


def score(m: dict) -> float:
    """条件を通った候補の順位（小さいほど良い）。"""
    return (m.get("text_kl") or 0.0) + (m.get("img_nll") or 0.0)


def brief(m: dict) -> dict:
    """ログ・保存用（行ごとの正誤は省く）。"""
    return {"acc": m["acc"], "pair_acc": m["pair_acc"], "text_kl": m["text_kl"], "img_nll": m["img_nll"],
            "n": {c: len(v) for c, v in m["correct"].items()}, "pairs": len(m["pairs"])}


# ---------------------------------------------------------------- 再開時の指紋
def _h(obj) -> str:
    """辞書は挿入順のまま直列化する（sort_keys しない）。choice の criteria は辞書の並びが選択肢の順なので、
    並べ替えると選択肢の順だけ違う問いが同じ指紋になってしまう。"""
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def file_sha256(path: str, _cache={}) -> str:  # noqa: B006
    st = __import__("os").stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        _cache[key] = h.hexdigest()
    return _cache[key]


def item_fingerprint(row: dict, resolve=lambda p: p) -> str:
    """1問の中身の指紋: 本文・設問・選択肢（順序つき）・教師分布・正解・画像の中身（バイト列の sha256）。id は含めない。"""
    body = {k: row.get(k) for k in ("type", "state", "question", "options", "option_texts", "option_keys", "values",
                                    "q", "target", "gold")}
    body["images"] = [file_sha256(resolve(p)) for p in (row.get("images") or [])]
    return _h(body)


def weights_fingerprint(model_dir: str) -> list:
    """重みの中身の指紋: *.safetensors と *.safetensors.index.json すべての sha256（大きさや時刻ではなくバイト列）。"""
    import os

    names = sorted(n for n in os.listdir(model_dir) if n.endswith(".safetensors") or n.endswith(".safetensors.index.json"))
    if not any(n.endswith(".safetensors") for n in names):
        raise FileNotFoundError(f"{model_dir} に重み（*.safetensors）がない")
    return [[n, file_sha256(os.path.join(model_dir, n))] for n in names]


def model_fingerprint(model_dir: str, serve_cfg: dict, max_pixels: int) -> str:
    """基準モデルと読み出しの条件の指紋: リビジョン・config・重みの中身（sha256）・温度・プロンプト・画素の上限。"""
    import os

    def rd(name):
        p = os.path.join(model_dir, name)
        return open(p, encoding="utf-8").read() if os.path.exists(p) else None

    return _h({"revision": rd(".h2o_revision"), "config": rd("config.json"),
               "weights": weights_fingerprint(model_dir),
               "temperature": serve_cfg.get("temperature"), "image": serve_cfg.get("image"),
               "prompt": serve_cfg.get("prompt"), "labels": serve_cfg.get("labels"), "max_pixels": max_pixels})


def data_fingerprint(pools: dict, resolve=lambda p: p) -> dict:
    """教材の分け方ごとの指紋（行の指紋を順序つきで）。"""
    return {k: _h([item_fingerprint(r, resolve) for r in v]) for k, v in sorted(pools.items())}


# ---------------------------------------------------------------- 教師の行の保留（#11）
def _top(v):
    m = max(v)
    idx = [i for i, x in enumerate(v) if x == m]
    return idx[0] if len(idx) == 1 else None  # 同率は None


def teacher_check(row, soft_margin: float = 0.7) -> tuple[bool, str]:
    """teacher の行を学習に使うか（使う, 理由）。判断は train の行の教師分布 target と正解 gold だけで行う（評価は見ない）。

    教師 KL ＋ 0.1 CE では、教師が正解と違う行で教師が勝ってしまうので、確定した正解と食い違う行は保留する。
    - one-hot の正解（choice / noul）: 教師の最上位が同率なら保留（tie）、正解と違えば保留（disagree）。
    - score（段階）で one-hot の正解: 段階には順序があるので、教師の期待段階が正解から 0.5 段より離れたら保留。
    - 軟ラベル（人手の割合などで one-hot でない正解）: 正解の最上位が soft_margin 以上ではっきりしているときだけ、
      教師の最上位と比べて違えば保留。はっきりしない（割れている）行は使う（soft_ambiguous）。
    - 正解が無い行は使う（no_gold）。
    """
    t, g = row.get("target"), row.get("gold")
    if t is None:
        return False, "no_target"
    if not g or sum(g) <= 0:
        return True, "no_gold"
    s = sum(t)
    t = [x / s for x in t]
    onehot = sum(1 for x in g if x > 0) == 1
    if row.get("type") == "score" and onehot:
        lv = max(range(len(g)), key=g.__getitem__)
        exp = sum(i * x for i, x in enumerate(t))
        return (True, "score_agree") if abs(exp - lv) <= 0.5 else (False, "score_far")
    if onehot:
        tt = _top(t)
        if tt is None:
            return False, "tie"
        return (True, "agree") if tt == g.index(max(g)) else (False, "disagree")
    gs = sum(g)
    gn = [x / gs for x in g]
    if max(gn) < soft_margin:
        return True, "soft_ambiguous"
    tt = _top(t)
    if tt is None:
        return False, "soft_tie"
    return (True, "soft_agree") if tt == gn.index(max(gn)) else (False, "soft_disagree")  # max(gn) ≥ 0.7 で最大は1つ


def filter_teacher(rows, soft_margin: float = 0.7):
    """(使う行, 保留した行と理由, 集計)。集計は理由ごと・型ごと・元データごとの数。"""
    keep, held, stats = [], [], {"reason": {}, "held_by_source": {}, "kept_by_source": {}}
    for r in rows:
        ok, why = teacher_check(r, soft_margin)
        key = f"{r.get('type')}:{why}"
        stats["reason"][key] = stats["reason"].get(key, 0) + 1
        bucket = "kept_by_source" if ok else "held_by_source"
        src = str(r.get("source"))
        stats[bucket][src] = stats[bucket].get(src, 0) + 1
        (keep if ok else held).append(r if ok else {"id": r.get("id"), "source": r.get("source"), "reason": why})
    stats["kept"], stats["held"] = len(keep), len(held)
    return keep, held, stats
