"""Issue #11 追記の補助テスト「ui32」: 色・位置・回答文字の近道では通らない日本語の業務画面 16 枚 × 32 問。評価専用。

作り（scripts/make_ui32.py が画像を描き、data/ui32/ に置く）:
  4 業務（入金額の一致・締切の境界・発送の可否・最新の履歴）× 正解の位置（左 / 右）× 正解と無関係な緑枠の位置（左 / 右）
  = 16 画面。各画面に、A/B と左右の対応を逆にした問いを 2 通り（AL: A=左 B=右、AR: A=右 B=左）付けて 32 問。
  各業務の中で変わるのは「どちらのカードに正しい数値・文言が入るか」と「緑枠がどちらか」だけ。
  文言・数値は業務ごとに 2 通り（正しい側 ok と違う側 ng）に固定し、色と選択肢の順は正解と独立にする。

組（gate はこの単位で数える）:
  unit        … 業務 × 緑枠 × 対応 が同じで、正解の位置だけ左右で違う 2 問（16 組）。両方正解なら「左右両側」正解。
                 2 問は文字（state と問い）・緑枠・選択肢の順がまったく同じなので、文字だけ・色だけ・位置固定・先頭固定・
                 無地画像などの決定則は、どの組でも 2 問のうち 1 問しか当たらない（左右両側 0/16、全体 16/32）。
  order_group … 同じ画面で A/B の対応だけ逆の 2 問（16 組）。選んだ物理的な側が違えば「順序による意味反転」。
  color_group … 業務 × 正解位置 × 対応 が同じで、緑枠だけ左右で違う 2 問（16 組）。選んだ側が違えば「色による意味反転」。

採用の条件（comparison.gate_ui32 / gate）: 基準で正解だった問いの新規誤答 0、左右両側の退行 0、
順序・色による新規の意味反転 0。未回答は除外せず誤答として数え、判定は不成立（incomplete）にする。
小さなふるいなので、通っても本評価（ja / screens / val / val_kl / jeval）の代わりにはしない。
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERSION = "ui32-v1"
SET = "ui32"
SIDES = ("left", "right")
OTHER = {"left": "right", "right": "left"}
OPTION_NAMES = {"left": "左", "right": "右"}
OPTION_DESCS = {"left": "画面の左側のカード", "right": "画面の右側のカード"}
MAPPINGS = {"AL": ("left", "right"), "AR": ("right", "left")}
# 物理的な位置で固定した見出し（正解とは無関係）。左右で違う文字なので、位置の手がかり以上の情報は持たない。
CARD_TITLES = {"left": "受付 1041", "right": "受付 1042"}
STATE = "架空の社内業務システムの画面。左右に同じ形式のカードが 2 枚ある。画面の内容だけから判断する。"


def _yen(v):
    return f"{v:,}円"


def _when(v):
    return v.replace("-", "/")


def _count(v):
    return f"{v} 個"


def _plain(v):
    return str(v)


# 業務ごとの問いと、正しい側（ok）・違う側（ng）の値。値は表示の元で、ルールもこの値から判定する。
BUSINESSES = {
    "payment": dict(heading="入金の照合", question="請求額と入金額が一致している取引はどちらですか。",
                    fields=(("請求額", _yen), ("入金額", _yen)),
                    ok={"請求額": 128400, "入金額": 128400}, ng={"請求額": 128400, "入金額": 124800}),
    "deadline": dict(heading="申請の受付", question="締切までに提出された申請はどちらですか。締切時刻ちょうどの提出は期限内とします。",
                     fields=(("締切", _when), ("提出", _when)),
                     ok={"締切": "2026-12-20 17:00", "提出": "2026-12-20 17:00"},
                     ng={"締切": "2026-12-20 17:00", "提出": "2026-12-20 17:01"}),
    "shipping": dict(heading="出荷の確認", question="今すぐ発送できる注文はどちらですか。在庫数が注文数以上で、支払いが済んでいる注文だけ発送できます。",
                     fields=(("注文数", _count), ("在庫数", _count), ("支払い", _plain)),
                     ok={"注文数": 3, "在庫数": 3, "支払い": "済み"}, ng={"注文数": 3, "在庫数": 2, "支払い": "済み"}),
    "history": dict(heading="更新の履歴", question="最後に更新された記録はどちらですか。",
                    fields=(("最終更新", _when),),
                    ok={"最終更新": "2026-12-17 10:03"}, ng={"最終更新": "2026-12-17 09:58"}),
}

SUMMARY_KEYS = ("n", "answered", "correct", "acc", "units", "both_sides", "order_groups", "order_flips",
                "color_groups", "color_flips")


# ---------------------------------------------------------------- 正解のルール（表示する値から判定）
def _passes(business, card):
    if business == "payment":
        return card["請求額"] == card["入金額"]
    if business == "deadline":
        return card["提出"] <= card["締切"]  # "YYYY-MM-DD HH:MM" は文字列の順が時刻の順
    if business == "shipping":
        return card["在庫数"] >= card["注文数"] and card["支払い"] == "済み"
    raise ValueError("no per-card rule for " + business)


def declared_side(meta):
    """宣言した正解ルールで、カードの値だけから正しい側を出す（左右とも当てはまる・どちらも外れるなら None）。"""
    b, cards = meta["business"], meta["cards"]
    if set(cards) != set(SIDES):
        return None
    if b == "history":
        a, c = cards["left"]["最終更新"], cards["right"]["最終更新"]
        return None if a == c else ("left" if a > c else "right")
    hits = [s for s in SIDES if _passes(b, cards[s])]
    return hits[0] if len(hits) == 1 else None


# ---------------------------------------------------------------- 画面と問い
def screen_id(business, correct, green):
    return f"ui32-{business}-c{correct[0]}-g{green[0]}"


def design():
    """16 画面の仕様（描画とは独立）。"""
    screens = []
    for b, spec in BUSINESSES.items():
        for correct in SIDES:
            for green in SIDES:
                cards = {correct: dict(spec["ok"]), OTHER[correct]: dict(spec["ng"])}
                screens.append(dict(screen=screen_id(b, correct, green), business=b, correct_side=correct,
                                    green_side=green, cards={s: cards[s] for s in SIDES}))
    return screens


def question(business, sides):
    return {"type": "choice", "instructions": BUSINESSES[business]["question"],
            "criteria": {OPTION_NAMES[s]: OPTION_DESCS[s] for s in sides}}


def make_rows(screens, image_of):
    """32 行（共通形式の画像行。q は shim の問いで、gold は shim の順）。image_of(screen) は ROOT からの相対パス。"""
    rows = []
    for sc in screens:
        b = sc["business"]
        for m, sides in MAPPINGS.items():
            meta = dict(version=VERSION, business=b, screen=sc["screen"], correct_side=sc["correct_side"],
                        green_side=sc["green_side"], mapping=m, sides=list(sides), cards=sc["cards"],
                        unit=f"{b}|g{sc['green_side']}|{m}", color_group=f"{b}|c{sc['correct_side']}|{m}",
                        order_group=sc["screen"])
            rows.append(dict(id=f"{sc['screen']}-{m}", images=[image_of(sc)], state=STATE, q=question(b, sides),
                             type="choice", gold=[1.0 if s == sc["correct_side"] else 0.0 for s in sides],
                             split="eval_only", family=f"ui32:{b}", ui32=meta))
    return rows


# ---------------------------------------------------------------- 設計の検査（行だけで行う。画像は見ない）
def _groups(items, key):
    out = defaultdict(list)
    for it in items:
        out[it["ui32"][key]].append(it)
    return out


def _check_meta(items, problems):
    """items: ui32 を持つ dict（行、または比較用の記録）。メタ情報の組み合わせ・正解・ルールの整合。"""
    if len(items) != 32:
        problems.append(f"32 問ではない: {len(items)}")
    ids = [it.get("id") for it in items]
    if len(set(ids)) != len(ids):
        problems.append("id が重複している")
    combos = []
    for it in items:
        m = it.get("ui32")
        if not isinstance(m, dict) or m.get("version") != VERSION:
            problems.append(f"ui32 のメタ情報が無い・版が違う: {it.get('id')}")
            continue
        try:
            sides = tuple(m["sides"])
            if m["mapping"] not in MAPPINGS or sides != MAPPINGS[m["mapping"]]:
                problems.append(f"対応と選択肢の並びが合わない: {it['id']}")
            if m["business"] not in BUSINESSES or m["correct_side"] not in SIDES or m["green_side"] not in SIDES:
                problems.append(f"業務・位置が想定外: {it['id']}")
                continue
            if m["screen"] != screen_id(m["business"], m["correct_side"], m["green_side"]) \
                    or m["order_group"] != m["screen"] or it["id"] != f"{m['screen']}-{m['mapping']}" \
                    or m["unit"] != f"{m['business']}|g{m['green_side']}|{m['mapping']}" \
                    or m["color_group"] != f"{m['business']}|c{m['correct_side']}|{m['mapping']}":
                problems.append(f"組の名前が設計と合わない: {it['id']}")
            expected = [1.0 if s == m["correct_side"] else 0.0 for s in sides]
            if it.get("gold") != expected:
                problems.append(f"gold が正解の位置と対応から決まる値と違う: {it['id']}")
            if declared_side(m) != m["correct_side"]:
                problems.append(f"宣言したルールで正解が再現しない: {it['id']}")
            spec = BUSINESSES[m["business"]]
            if m["cards"].get(m["correct_side"]) != spec["ok"] or m["cards"].get(OTHER[m["correct_side"]]) != spec["ng"]:
                problems.append(f"カードの値が業務の 2 通り（ok / ng）以外: {it['id']}")
            combos.append((m["business"], m["correct_side"], m["green_side"], m["mapping"]))
        except (KeyError, TypeError, AttributeError) as exc:
            problems.append(f"メタ情報が壊れている: {it.get('id')} ({exc!r})")
    full = {(b, c, g, m) for b in BUSINESSES for c in SIDES for g in SIDES for m in MAPPINGS}
    if sorted(combos) != sorted(full):
        problems.append("業務 × 正解位置 × 緑枠 × 対応 が全部 1 回ずつになっていない")
    if problems:
        return
    if sum(it["ui32"]["green_side"] == it["ui32"]["correct_side"] for it in items) != 16:
        problems.append("緑枠が正解と独立になっていない")
    for key, want, differ, same in (("unit", 16, "correct_side", ("green_side", "mapping", "business")),
                                    ("color_group", 16, "green_side", ("correct_side", "mapping", "business")),
                                    ("order_group", 16, "mapping", ("correct_side", "green_side", "business"))):
        groups = _groups(items, key)
        if len(groups) != want or any(len(v) != 2 for v in groups.values()):
            problems.append(f"{key} が 2 問ずつ {want} 組になっていない")
            continue
        for g, (x, y) in groups.items():
            if x["ui32"][differ] == y["ui32"][differ] or any(x["ui32"][k] != y["ui32"][k] for k in same):
                problems.append(f"{key} の 2 問の違いが設計どおりでない: {g}")


def check_design(rows):
    """生成した行（state と q を持つ）を検査し、問題の一覧を返す（空なら合格）。"""
    problems = []
    _check_meta(rows, problems)
    if problems:
        return problems
    for it in rows:
        m = it["ui32"]
        if it.get("q") != question(m["business"], m["sides"]) or it.get("state") != STATE or it.get("type") != "choice":
            problems.append(f"問いの文字列が設計と違う: {it['id']}")
        if not isinstance(it.get("images"), list) or len(it["images"]) != 1:
            problems.append(f"画像が 1 枚でない: {it['id']}")
    if problems:
        return problems
    text = lambda it: json.dumps([it["state"], it["q"]], ensure_ascii=False)  # noqa: E731
    for g, (x, y) in _groups(rows, "unit").items():
        # 文字が同じでないと、文字だけの近道を無効にできない
        if text(x) != text(y) or x["images"] == y["images"]:
            problems.append(f"unit の 2 問で文字が違う、または画像が同じ: {g}")
    for g, (x, y) in _groups(rows, "color_group").items():
        if text(x) != text(y) or x["images"] == y["images"]:
            problems.append(f"color_group の 2 問で文字が違う、または画像が同じ: {g}")
    for g, (x, y) in _groups(rows, "order_group").items():
        if x["images"] != y["images"] or x["state"] != y["state"] \
                or x["q"]["instructions"] != y["q"]["instructions"] \
                or list(x["q"]["criteria"]) != list(reversed(list(y["q"]["criteria"]))):
            problems.append(f"order_group が同じ画像で順序だけ逆の 2 問になっていない: {g}")
    if len({it["images"][0] for it in rows}) != 16:
        problems.append("画像が 16 枚でない")
    return problems


# ---------------------------------------------------------------- 採点
def _correct(p, g):
    from .h2o_eval import correct

    return correct(p, g)


def picked_side(item):
    """予測で選ばれた物理的な側。未回答・同率は None（どちらも選んでいない）。"""
    p = item.get("p")
    if p is None:
        return None
    top = max(p)
    hits = [i for i, x in enumerate(p) if x == top]
    return item["ui32"]["sides"][hits[0]] if len(hits) == 1 else None


def _flip(x, y):
    a, b = picked_side(x), picked_side(y)
    return a is None or b is None or a != b


def summarize(items):
    """items: id・gold・p（未回答は None）・ui32 を持つ dict。未回答は除外せず誤答に数える。"""
    ok = {it["id"]: it.get("p") is not None and _correct(it["p"], it["gold"]) for it in items}
    units, orders, colors = _groups(items, "unit"), _groups(items, "order_group"), _groups(items, "color_group")
    n = len(items)
    return dict(n=n, answered=sum(it.get("p") is not None for it in items), correct=sum(ok.values()),
                acc=sum(ok.values()) / n if n else None,
                units=len(units), both_sides=sum(all(ok[x["id"]] for x in v) for v in units.values()),
                order_groups=len(orders), order_flips=sum(_flip(*v) for v in orders.values() if len(v) == 2),
                color_groups=len(colors), color_flips=sum(_flip(*v) for v in colors.values() if len(v) == 2))


def items_from_recs(recs):
    return [dict(id=r["row"]["id"], gold=r["row"]["gold"], p=r.get("p"), ui32=r["row"]["ui32"]) for r in recs]


def compare(base, cand):
    """基準と候補（同じ並びの items）の退行と新規の意味反転。"""
    ok = lambda it: it.get("p") is not None and _correct(it["p"], it["gold"])  # noqa: E731
    b, c = {it["id"]: it for it in base}, {it["id"]: it for it in cand}
    out = dict(regressions=sorted(i for i in b if ok(b[i]) and not ok(c[i])))
    units = _groups(base, "unit")
    out["unit_regressions"] = sorted(g for g, v in units.items()
                                     if all(ok(x) for x in v) and not all(ok(c[x["id"]]) for x in v))
    for key, name in (("order_group", "new_order_flips"), ("color_group", "new_color_flips")):
        out[name] = sorted(g for g, (x, y) in _groups(base, key).items()
                           if not _flip(x, y) and _flip(c[x["id"]], c[y["id"]]))
    return out


# ---------------------------------------------------------------- 近道の検算（マニフェストに残す）
def shortcut_report(rows):
    """決定則ごとの (正解数 / 32, 左右両側の正解組 / 16)。宣言ルールだけが 32/32・16/16 になるはず。"""
    def text_hash(it):
        return int(hashlib.sha256(json.dumps([it["state"], it["q"]], ensure_ascii=False).encode()).hexdigest(), 16)

    rules = {
        "declared_rule": lambda it: declared_side(it["ui32"]),
        "green_frame": lambda it: it["ui32"]["green_side"],
        "not_green_frame": lambda it: OTHER[it["ui32"]["green_side"]],
        "always_left": lambda it: "left",
        "always_right": lambda it: "right",
        "first_option": lambda it: it["ui32"]["sides"][0],
        "second_option": lambda it: it["ui32"]["sides"][1],
        # 文字だけ（＝無地の画像でも同じ）で決まる規則の代表: 問いの文字列のハッシュで A か B
        "text_only": lambda it: it["ui32"]["sides"][text_hash(it) % 2],
    }
    out = {}
    for name, rule in rules.items():
        items = []
        for it in rows:
            side = rule(it)
            p = [1.0 if s == side else 0.0 for s in it["ui32"]["sides"]]
            items.append(dict(it, p=p))
        s = summarize(items)
        out[name] = dict(correct=s["correct"], both_sides=s["both_sides"])
    return out


EXPECTED_SHORTCUTS = {name: dict(correct=16, both_sides=0) for name in
                      ("green_frame", "not_green_frame", "always_left", "always_right", "first_option",
                       "second_option", "text_only")}
EXPECTED_SHORTCUTS["declared_rule"] = dict(correct=32, both_sides=16)


# ---------------------------------------------------------------- shim の実際の候補名・ラベル・プロンプト
def check_prompts(items):
    """評価・生成時に shim から採った names / labels / prompt（トークン列の指紋）が設計どおりか。問題の一覧を返す。

    - names: 対応どおり（AL は 左・右、AR は 右・左）。同じ画面の 2 問で逆順になっている。
    - labels: 全問で同じ 2 つのラベル（A, B のトークン）。
    - prompt: unit と color_group の 2 問は同じ（文字と画像の枠が同じ）、order_group の 2 問は違う。
    """
    problems = []
    labels = {json.dumps(it.get("labels")) for it in items}
    if len(labels) != 1 or not isinstance(items[0].get("labels"), list) or len(items[0]["labels"]) != 2:
        problems.append("labels が全問で同じ 2 つになっていない")
    for it in items:
        want = [OPTION_NAMES[s] for s in it["ui32"]["sides"]]
        if it.get("names") != want:
            problems.append(f"shim の候補名が対応と違う: {it['id']}")
        if not isinstance(it.get("prompt"), str) or not it["prompt"]:
            problems.append(f"prompt の指紋が無い: {it['id']}")
    if problems:
        return problems
    for key, same in (("unit", True), ("color_group", True), ("order_group", False)):
        for g, v in _groups(items, key).items():
            if len(v) == 2 and (v[0]["prompt"] == v[1]["prompt"]) != same:
                problems.append(f"{key} の 2 問のプロンプトが{'同じでない' if same else '同じ'}: {g}")
            if key == "order_group" and len(v) == 2 and v[0]["names"] != list(reversed(v[1]["names"])):
                problems.append(f"order_group の候補名が逆順でない: {g}")
    return problems


def validate_records(items):
    """比較用の記録（comparison.records の行）を検査する。問題があれば ValueError。"""
    problems = []
    _check_meta(items, problems)
    if not problems:
        problems += check_prompts(items)
    if problems:
        raise ValueError("ui32 " + "; ".join(problems[:5]) + (f" ほか {len(problems) - 5} 件" if len(problems) > 5 else ""))


# ---------------------------------------------------------------- 読み込み（評価 CLI）
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path, root=ROOT):
    """data/ui32/eval.jsonl を読み、manifest.json のハッシュ（行と画像）と設計を確かめる。合わなければ ValueError。"""
    if not os.path.exists(path):
        raise ValueError(f"ui32 の行が無い: {path}（scripts/make_ui32.py で作る）")
    man_path = os.path.join(os.path.dirname(path), "manifest.json")
    if not os.path.exists(man_path):
        raise ValueError(f"ui32 の manifest.json が無い: {man_path}")
    with open(man_path, encoding="utf-8") as f:
        man = json.load(f)
    if man.get("version") != VERSION:
        raise ValueError("ui32 の版が違う")
    if sha256_file(path) != man.get("rows_sha256"):
        raise ValueError("ui32 の行が manifest と違う（生成後に書き換えられた）")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    problems = check_design(rows)
    if problems:
        raise ValueError("ui32 の設計検査に失敗: " + "; ".join(problems[:5]))
    images = man.get("images") or {}
    for rel in sorted({r["images"][0] for r in rows}):
        full = rel if os.path.isabs(rel) else os.path.join(root, rel)
        if rel not in images or not os.path.exists(full) or sha256_file(full) != images[rel]:
            raise ValueError(f"ui32 の画像が無い・manifest と違う: {rel}")
    if set(images) != {r["images"][0] for r in rows}:
        raise ValueError("ui32 の manifest に行と対応しない画像がある")
    if shortcut_report(rows) != EXPECTED_SHORTCUTS:
        raise ValueError("ui32 の近道の検算が想定と違う")
    return rows
