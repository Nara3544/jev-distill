"""dev だけを広げた lora-synth の検査。mlx も torch も import しない。既存のデータは読むだけ。

  compare_base … train / eval が元の版と同じ行・同じ画像か。元の dev の行がそのまま残っているか。足した行が dev 専用の族だけか
  distinct     … 足した族どうし・元の族との違い（判定の関数が別か、問いの文が似すぎていないか）
  novelty      … 足した行と、既存の教材・評価（CORPORA）との重なり（本文・画像・鍵・id・16 文字の断片）
  families     … expert ごとの dev の独立な族の数（improvement_cycle の選抜と同じ数え方）

機械の検査で分かるのは「同じ文・同じ関数ではない」ことまで。意味の違いは、ひな形の note と LORA_SYNTH.md の表で人が確かめる。
"""
from __future__ import annotations

import difflib
import glob
import os
import re
import unicodedata
from collections import Counter

from . import synth_core as core
from .improvement_cycle import EXPERTS, independent_units, text_of

# 重なりを調べる既存の教材・評価（保留中の外部教材は含めない）
CORPORA = ("data/*.jsonl", "data/v2/*.jsonl", "data/screens/*.jsonl", "data/screens-v2/*.jsonl", "data/screens-v3/*.jsonl",
           "data/ui32/*.jsonl", "data/dev-ja/*.jsonl", "data/lora-synth/v1-small/*.jsonl",
           "data/lora-synth/v1-small-export/*.jsonl")
SHINGLE = 16
MAX_SHARED = 0.3        # 1 行の断片のうち、既存と共有してよい割合の上限
MAX_QUESTION_SIM = 0.75  # 違う族の問いの文の似かたの上限（名前・数字は伏せて比べる）
_KANA = re.compile(r"[\u3040-\u30ff]")


def is_extra(row) -> bool:
    t = core.TEMPLATES.get(row.get("template"))
    return bool(t and t.dev_only)


def _portable(row, root):
    r = dict(row)
    if r.get("images"):
        r["images"] = [os.path.relpath(core.resolve(p), os.path.abspath(root)) for p in r["images"]]
    return r


def compare_base(by, root, base, base_root) -> tuple:
    errors, rep = [], {}
    for s in core.SPLIT_ORDER:
        new = {r["id"]: _portable(r, root) for r in by.get(s, [])}
        old = {r["id"]: _portable(r, base_root) for r in base.get(s, [])}
        changed = sorted(i for i in old if new.get(i) != old[i])
        added = sorted(set(new) - set(old))
        bad = [i for i in added if s != "dev" or not is_extra(new[i])]
        broken = [i for i, r in new.items() for p, sha in zip(r.get("images") or (), r.get("image_sha256") or ())
                  if not os.path.exists(os.path.join(root, p)) or core.file_sha256(os.path.join(root, p)) != sha]
        rep[s] = {"base_rows": len(old), "rows": len(new), "unchanged": len(old) - len(changed), "added": len(added)}
        if not old:
            errors.append(f"{s}: 元の版に行がない")
        if changed:
            errors.append(f"{s}: 元の行が変わったか無くなった {len(changed)} 件: {changed[:3]}")
        if bad:
            errors.append(f"{s}: dev 専用の族でない行が増えた {len(bad)} 件: {bad[:3]}")
        if broken:
            errors.append(f"{s}: 画像が記録と違う {len(broken)} 件: {broken[:3]}")
    rep["eval_digest_same"] = core.rows_digest(by.get("eval", []), root) == core.rows_digest(base.get("eval", []), base_root) \
        and core.images_digest(by.get("eval", [])) == core.images_digest(base.get("eval", []))
    if not rep["eval_digest_same"]:
        errors.append("eval の指紋が元の版と違う")
    return rep, errors


def _norm(s) -> str:
    """空白を除き、数字を 0 にそろえる（数字だけ違う文は同じとみなす）。"""
    return re.sub(r"\d", "0", re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s)).lower()))


def _mask(q) -> str:
    """問いの文から、かぎ括弧の中・人名・数字を伏せる。"""
    return re.sub(r"[^、。「」のがはを]{1,6}さん", "Nさん", re.sub(r"「[^」]*」", "「」", _norm(q)))


def _truth_sig(t):
    c = t.truth.__code__
    return c.co_code, repr([k for k in c.co_consts if not hasattr(k, "co_code")]), c.co_names


def distinct(by) -> tuple:
    errors = []
    extra = sorted({r["template"] for r in by.get("dev", []) if is_extra(r)})
    sig = Counter(_truth_sig(core.TEMPLATES[n]) for n in extra)
    if any(c > 1 for c in sig.values()):
        errors.append("判定の関数が同じ dev 専用の族がある")
    if any(len(core.TEMPLATES[n].families) != 1 or not core.TEMPLATES[n].note for n in extra):
        errors.append("dev 専用のひな形は 1 つの族と説明（note）を持つ")
    qs = {}
    for rows in by.values():
        for r in rows:
            qs.setdefault(r["template"], set()).add(_mask(text_of(r)))
    worst = (0.0, None, None)
    for n in extra:
        for m in qs:
            if m == n or (m in extra and m < n):
                continue
            s = max(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() for a in qs[n] for b in qs[m])
            worst = max(worst, (s, n, m))
            if s > MAX_QUESTION_SIM:
                errors.append(f"問いの文が似すぎている（{s:.2f}）: {n} と {m}")
    return {"templates": len(extra), "distinct_rules": len(sig),
            "closest_questions": {"similarity": round(worst[0], 3), "pair": worst[1:], "limit": MAX_QUESTION_SIM}}, errors


def _grams(s):
    return {s[i:i + SHINGLE] for i in range(len(s) - SHINGLE + 1)}


def _body(r) -> str:
    """比べる本文。画像の行の state は決まり文句なので、問いだけを見る。"""
    return _norm(text_of(r)) if r.get("images") else _norm(str(r.get("state", "")) + text_of(r))


def novelty(rows, files) -> tuple:
    mine = {r["id"]: _grams(_body(r)) for r in rows}
    want = set().union(*mine.values()) if mine else set()
    bodies, keys = {_body(r): r["id"] for r in rows}, {k for r in rows for k in r["family_keys"] + r["content_keys"]}
    shas, ids = {s for r in rows for s in r.get("image_sha256") or ()}, set(mine)
    hit, seen, n, imgs = {"text": set(), "key": set(), "image": set(), "id": set()}, set(), 0, set()
    for f in files:
        for r in core.read_jsonl(f):
            n += 1
            if str(r.get("id")) in ids:
                hit["id"].add(str(r["id"]))
            hit["key"] |= keys & (set(r.get("family_keys") or ()) | set(r.get("content_keys") or ()))
            imgs |= {core.resolve(p) for p in r.get("images") or ()}
            b = _body(r)
            if b in bodies:
                hit["text"].add(bodies[b])
            if _KANA.search(b):
                seen |= want & _grams(b)
    for p in imgs:
        if os.path.exists(p) and core.file_sha256(p) in shas:
            hit["image"].add(p)
    share = sorted(((len(g & seen) / len(g), i) for i, g in mine.items() if g), reverse=True)
    rep = {"files": [os.path.relpath(f, core.ROOT) for f in files], "rows_checked": n, "images_checked": len(imgs),
           "overlaps": {k: len(v) for k, v in hit.items()}, "shingle_chars": SHINGLE,
           "max_shared_shingles": [round(share[0][0], 4), share[0][1]] if share else None}
    errors = [f"既存のデータと重なる（{k}）: {sorted(v)[:3]}" for k, v in hit.items() if v]
    over = [i for s, i in share if s > MAX_SHARED]
    if over:
        errors.append(f"既存の文と断片を {MAX_SHARED} より多く共有する行 {len(over)} 件: {over[:3]}")
    return rep, errors


def families(by) -> dict:
    out = {}
    for ex, doms in EXPERTS.items():
        dev = [r for r in by.get("dev", []) if r["domain"] in doms]
        unit = independent_units(dev)
        out[ex] = {"rows": len(dev), "families": len(set(unit.values())),
                   "added_families": len({unit[r["id"]] for r in dev if is_extra(r)}),
                   "by_domain": {d: len({unit[r["id"]] for r in dev if r["domain"] == d}) for d in doms}}
    return out


def devcheck(root, base_root, min_families=25, corpora=True) -> dict:
    by, base = core.load_dataset(root), core.load_dataset(base_root)
    core.load_templates(sorted({r["domain"] for v in by.values() for r in v}) or core.DOMAINS)
    errors = list(core.check_rows(by)["errors"])
    same, e = compare_base(by, root, base, base_root)
    errors += e
    dist, e = distinct(by)
    errors += e
    fam = families(by)
    for ex in ("image", "operation"):
        if fam[ex]["families"] < min_families:
            errors.append(f"{ex}: dev の独立な族が {fam[ex]['families']}（目標 {min_families}）")
    rep = {"data": core.publish_path(root), "base": core.publish_path(base_root), "base_compare": same, "distinct": dist,
           "families": fam}
    if corpora:
        own = os.path.abspath(root) + os.sep
        files = sorted({p for g in CORPORA for p in glob.glob(os.path.join(core.ROOT, g)) if not p.startswith(own)})
        rep["novelty"], e = novelty([r for r in by.get("dev", []) if is_extra(r)], files)
        errors += e
    rep["errors"] = errors
    return rep
