"""問題族（family）でデータを分ける。torch も mlx も使わない。

同じ本文（schema.content_key: state と question を正規化した鍵）か、同じ group_id でつながる行は、
鎖状につながるものも含めて全部 1 つの族にする（union-find）。分割は族単位で行い、族が分割をまたがないようにする。

  fam = families(rows)                      # 行の位置 → 族の鍵
  pick, rest = take_families(rows, n, seed) # 族ごとに n 行ほど取る（seed 固定で同じ結果）
  overlaps({"train": a, "val": b})          # 分割をまたぐ本文・group_id の一覧（空なら OK）
"""
from __future__ import annotations

import random

from .schema import content_key


def _gid(r):
    g = r.get("group_id")
    return str(g) if g not in (None, "") else None


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def families(rows) -> list[str]:
    """各行の族の鍵（族に属する content_key の最小値。行の並びや id に左右されない）。"""
    n = len(rows)
    uf = _UF(n)
    first = {}
    keys = [content_key(r) for r in rows]
    for i, r in enumerate(rows):
        for node in (("k", keys[i]), ("g", _gid(r))):
            if node[1] is None:
                continue
            if node in first:
                uf.union(first[node], i)
            else:
                first[node] = i
    rep = {}
    for i in range(n):
        root = uf.find(i)
        rep[root] = min(rep.get(root, keys[i]), keys[i])
    return [rep[uf.find(i)] for i in range(n)]


def take_families(rows, n_rows, seed, eligible=None, max_family=None):
    """族単位で n_rows 行ほどを取り出す。(取った行, 残りの行)。

    - 族の並びは族の鍵を sort してから Random(seed) で混ぜる（同じ seed なら同じ結果）。
    - eligible(row) が偽の行は「数に入れない」が、族ごと移る（同族が残りに漏れないように）。
    - 1 つの族が大きすぎて n_rows を超えるときは飛ばす（max_family 行を超える族も飛ばす）。
    """
    fam = families(rows)
    size, el = {}, {}
    for r, f in zip(rows, fam):
        size[f] = size.get(f, 0) + 1
        if eligible is None or eligible(r):
            el[f] = el.get(f, 0) + 1
    order = sorted(size)
    random.Random(seed).shuffle(order)
    pick, got = set(), 0
    for f in order:
        if got >= n_rows:
            break
        c = el.get(f, 0)
        if c == 0:
            continue
        if got + c > n_rows and got > 0:
            continue
        if max_family is not None and size[f] > max_family:
            continue
        pick.add(f)
        got += c
    took = [r for r, f in zip(rows, fam) if f in pick]
    rest = [r for r, f in zip(rows, fam) if f not in pick]
    return took, rest


def overlaps(named: dict) -> list[dict]:
    """分割をまたいで同じ本文（content_key）か同じ group_id を持つ行。空なら分割は族単位で閉じている。"""
    seen = {}
    out = []
    for name, rows in named.items():
        for r in rows:
            for kind, v in (("content_key", content_key(r)), ("group_id", _gid(r))):
                if v is None:
                    continue
                other = seen.get((kind, v))
                if other is not None and other[0] != name:
                    out.append({"kind": kind, "value": v, "splits": [other[0], name], "ids": [other[1], r.get("id")]})
                else:
                    seen.setdefault((kind, v), (name, r.get("id")))
    return out


def drop_touching(rows, others):
    """others（別の分割の行）と族でつながる行を rows から外す。(残す行, 外した数)。"""
    if not others:
        return list(rows), 0
    allrows = list(rows) + list(others)
    fam = families(allrows)
    bad = set(fam[len(rows):])
    keep = [r for r, f in zip(rows, fam[: len(rows)]) if f not in bad]
    return keep, len(rows) - len(keep)


def _screen_keys(r):
    """画像の行の族の鍵（screens-v3 の family_keys / content_keys。タイトルバーを除いた画面内容）。"""
    return set(r.get("family_keys") or ()) | set(r.get("content_keys") or ())


def _drop_touching_pairs(rows, block_keys, block_images, image_key):
    """block と族の鍵か画像が重なる行を、ペアごと外す。(残す行, 外した行数)"""
    bad = set()
    for r in rows:
        if _screen_keys(r) & block_keys or (image_key is not None and image_key(r) in block_images):
            bad.add(r["pair_id"])
    keep = [r for r in rows if r["pair_id"] not in bad]
    return keep, len(rows) - len(keep)


def split_training(rows, screens, *, dev_text_n, replay_n, dev_image_pairs, seed, sources=None, holdout=(),
                   image_key=None, dev_screens=None, holdout_screens=()):
    """train_h2o_student.py の教材の分け方（族単位、seed 固定）。

    rows     : data/train.jsonl の行。dev（教師分布つき）→ replay → teacher の順に、族ごと取る。
    holdout  : 学習にも dev にも使ってはいけない行（val / val_kl など）。これと族でつながる行は先に外す。
    screens  : 画像の対照ペア。dev_screens を渡せばそれを dev にし（screens-v3）、無ければペアごと dev / 学習に分ける。
               image_key(row) を渡すと、dev と同じ画像を含む学習ペアも外す。
    holdout_screens: 評価の画像（screens-v3/eval.jsonl）。族の鍵（family_keys / content_keys）か画像が重なる
               dev / 学習のペアは外す。dev と族が重なる学習のペアも外す。
    戻り: dict(dev_text, replay, teacher, dev_image, image, dropped_holdout, dropped_image_dup)
    """
    rows, dropped = drop_touching(list(rows), list(holdout))
    dev_text, rest = take_families(rows, dev_text_n, seed, eligible=lambda r: r.get("target") is not None)
    replay, rest = take_families(rest, replay_n, seed + 101)
    replay = [dict(r, target=None, gold=None) for r in replay]
    teacher = [r for r in rest if r.get("target") is not None and (sources is None or r.get("source") in sources)]
    if dev_screens is not None:
        # screens-v3: dev は生成時に族を分けた別ファイル（dev.jsonl）
        dev_image, image = list(dev_screens), list(screens)
    else:
        pair_ids = sorted({r["pair_id"] for r in screens})
        random.Random(seed + 1).shuffle(pair_ids)
        dev_pairs = set(pair_ids[:dev_image_pairs])
        dev_image = [r for r in screens if r["pair_id"] in dev_pairs]
        image = [r for r in screens if r["pair_id"] not in dev_pairs]
    # 評価の画像（holdout_screens）と族・画像が重なる dev / 学習のペア、dev と重なる学習のペアを外す
    hold = list(holdout_screens)
    hk = {k for r in hold for k in _screen_keys(r)}
    hi = {image_key(r) for r in hold} if image_key is not None else set()
    dev_image, dup_dev = _drop_touching_pairs(dev_image, hk, hi, image_key)
    dk = hk | {k for r in dev_image for k in _screen_keys(r)}
    di = hi | ({image_key(r) for r in dev_image} if image_key is not None else set())
    image, dup = _drop_touching_pairs(image, dk, di, image_key)
    if not dev_text:
        raise ValueError("dev に使える行（教師分布つき）が 0 問")
    return {"dev_text": dev_text, "replay": replay, "teacher": teacher, "dev_image": dev_image, "image": image,
            "dropped_holdout": dropped, "dropped_image_dup": dup, "dropped_dev_image_dup": dup_dev}
