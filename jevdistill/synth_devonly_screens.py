"""dev 専用の問題族（画像: 画面認識・操作判断・状態変化）。train / eval / 類題には使わない。.venv-h2o（Pillow）で動かす。

既存のひな形（進捗・ボタンの有効無効・端の状態・未承認の行・待つか再試行か・二重送信・値の変化・保存・設定）とも、
screens-v3 / ui32 の問いとも、見るものと判定の規則が違う問いだけを置く。1 ひな形 = 1 族 = 1 つの判定の規則。
描画は synth_screens の Canvas を共通で使う。組の 2 問は state と問いが同じで、画像の 1 か所だけが違う。
"""
from __future__ import annotations

import math

from .synth_core import Template, register
from .synth_screens import AMBER, GREEN, GREY, RED, S, WHITE, base, blend, canvas, noul_q

FAM = [("core",)]
ONE = "画面の画像が1枚ある。写っている内容だけで答える。"
TWO = "同じ画面を続けて撮った画像が2枚ある。1枚目が先、2枚目が後。写っている内容だけで答える。"


def reg(name, domain, qtype, pair, truth, render, note):
    two = domain == "state_change"
    register(Template(name, domain, "image", qtype, FAM, pair, truth, render, dev_only=True, note=note,
                      state=lambda sh: f"{sh['app']}。" + (TWO if two else ONE)))


def people(r, n):
    return [f"{s} {r.choice(base.GIVEN)}" for s in r.sample(base.SURNAMES, n)]


def ctext(c, cx, y, s, px=16, color=None):
    c.text((cx - c.text_w(s, px) / 2, y), s, px, color)


def frame(c, title, x0=60, y0=66, x1=900, y1=500):
    """題名つきの白い枠。戻り: 設計座標 (960 幅) → 画素 の関数 2 つ。"""
    c.chrome("")
    c.panel([c.X(x0), c.Y(y0), c.X(x1), c.Y(y1)])
    c.text((c.X(x0 + 24), c.Y(y0 + 14)), title, 20)
    return c.X, c.Y


def line(c, pts, color=None, width=2):
    c.d.line(pts, fill=color or c.theme["border"], width=max(1, S(c, width)))


def pick2(r, seq):
    a, b = r.sample(list(seq), 2)
    return a, b


# ================================================================ 画面認識 1: 並べ替えの基準の列
SORT_COLS = [("code", "管理番号"), ("date", "受付日"), ("amount", "金額"), ("count", "数量")]


def _so_pair(ctx, fam):
    r = ctx.rng
    n = 5
    rows = [list(t) for t in zip(r.sample(range(1000, 9999), n), r.sample(range(1, 29), n), r.sample(range(11, 900), n),
                                 r.sample(range(2, 99), n))]
    a, b = pick2(r, range(4))
    shared = {"app": "修理の受付簿", "rows": rows, "month": r.randint(1, 12)}
    return {"shared": shared, "variants": [{"col": a, "desc": r.random() < 0.5}, {"col": b, "desc": r.random() < 0.5}],
            "question": "受付の一覧は、どの列の値を基準にして並んでいるか", "options": [(k, f"「{lab}」の列") for k, lab in SORT_COLS],
            "tags": ["table"]}


def _so_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "修理の受付簿", y1=430)
    for k, (_key, lab) in enumerate(SORT_COLS):
        mark = ("▼" if f["desc"] else "▲") if k == f["col"] else ""
        c.text((X(96 + 200 * k), Y(124)), lab + mark, 16, c.theme["sub"])
    line(c, [X(84), Y(154), X(876), Y(154)])
    for i, rw in enumerate(sorted(sh["rows"], key=lambda t: t[f["col"]], reverse=f["desc"])):
        vals = [f"R-{rw[0]}", f"{sh['month']}月{rw[1]}日", f"{rw[2] * 100:,}円", f"{rw[3]}個"]
        for k, v in enumerate(vals):
            c.text((X(96 + 200 * k), Y(168 + 48 * i)), v, 16)
    return [c]


reg("dx_sc_sort_column", "screen", "choice", _so_pair, lambda f, s: SORT_COLS[f["col"]][0], _so_render,
    "見出しの▲▼と並び順から、並べ替えの基準の列を読む")


# ================================================================ 画面認識 2: 絞り込みの条件を全部満たすか
FL = {"地区": ["北", "南", "東", "西"], "種別": ["新築", "改修", "点検"], "担当の班": ["1班", "2班", "3班", "4班"]}


def _fl_pair(ctx, fam):
    r = ctx.rng
    item = {k: r.choice(v) for k, v in FL.items()}
    free = r.choice([*FL, None])  # 「すべて」にしておく条件
    ok = {k: ("すべて" if k == free else item[k]) for k in FL}
    k = r.choice([x for x in FL if x != free])
    ng = dict(ok, **{k: r.choice([x for x in FL[k] if x != item[k]])})
    shared = {"app": "工事の検索", "item": item, "no": r.randint(100, 999)}
    return {"shared": shared, "variants": [{"cond": ok}, {"cond": ng}],
            "question": noul_q("上の条件のまま検索したとき、下の「探している工事」は結果に出てくるか",
                               "上の条件のまま検索したとき、下の「探している工事」は結果から漏れるか"), "tags": []}


def _fl_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "検索の条件（すべてに当てはまる工事だけが出る）")
    for k, (lab, v) in enumerate(f["cond"].items()):
        x = 90 + 262 * k
        c.text((X(x), Y(122)), lab, 15, c.theme["sub"])
        c.d.rounded_rectangle([X(x), Y(148), X(x + 230), Y(192)], radius=S(c, 6), outline=c.theme["border"], width=2)
        c.text((X(x + 14), Y(158)), v, 17)
        c.d.polygon([(X(x + 200), Y(166)), (X(x + 216), Y(166)), (X(x + 208), Y(177))], fill=c.theme["sub"])
    c.button([X(90), Y(212), X(200), Y(250)], "検索", c.accent)
    line(c, [X(84), Y(274), X(876), Y(274)])
    c.text((X(90), Y(290)), f"探している工事（受付 {sh['no']}）", 17)
    for k, (lab, v) in enumerate(sh["item"].items()):
        c.text((X(90), Y(332 + 40 * k)), lab, 15, c.theme["sub"])
        c.text((X(240), Y(330 + 40 * k)), v, 17)
    return [c]


reg("dx_sc_filter_match", "screen", "noul", _fl_pair,
    lambda f, s: all(v in ("すべて", s["item"][k]) for k, v in f["cond"].items()), _fl_render,
    "対象の項目が、選ばれた絞り込みの条件をすべて満たすか（論理積）")


# ================================================================ 画面認識 3: 通路側の空席
def _st_pair(ctx, fam):
    r = ctx.rng
    rows = 4
    seats = [f"{i + 1}{k}" for i in range(rows) for k in "ABCD"]
    aisle = [s for s in seats if s[1] in "BC"]
    window = [s for s in seats if s[1] in "AD"]
    a, b = pick2(r, aisle)
    w1, w2 = pick2(r, window)
    shared = {"app": "送迎バスの座席表", "rows": rows, "cand": [a, b, w1, w2]}
    return {"shared": shared, "variants": [{"vacant": sorted([a, w1])}, {"vacant": sorted([b, w1])}],
            "question": "通路に面した席のうち、空いているのはどれか", "options": [(s, f"{s} の席") for s in sorted([a, b, w1, w2])],
            "tags": []}


def _st_truth(f, shared):
    hit = [s for s in f["vacant"] if s[1] in "BC"]
    if len(hit) != 1:
        raise ValueError("通路側の空席が 1 つでない")
    return hit[0]


def _st_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "座席表（前）")
    xs = {"A": 150, "B": 290, "C": 530, "D": 670}
    ctext(c, X(475), Y(130), "通路", 15, c.theme["sub"])
    ctext(c, X(105), Y(290), "窓", 15, c.theme["sub"])
    ctext(c, X(845), Y(290), "窓", 15, c.theme["sub"])
    for i in range(sh["rows"]):
        for k, x in xs.items():
            s = f"{i + 1}{k}"
            y = 124 + 90 * i
            empty = s in f["vacant"]
            c.d.rounded_rectangle([X(x), Y(y), X(x + 124), Y(y + 72)], radius=S(c, 8), outline=c.theme["sub"], width=2,
                                  fill=c.theme["panel"] if empty else blend(c.theme["panel"], GREY, 0.45))
            ctext(c, X(x + 62), Y(y + 10), s, 17)
            ctext(c, X(x + 62), Y(y + 38), "空席" if empty else "予約済", 14)
    return [c]


reg("dx_sc_seat_aisle", "screen", "choice", _st_pair, _st_truth, _st_render,
    "座席図の位置関係から、空席のうち通路に面したものを選ぶ")


# ================================================================ 画面認識 4: パンくずの 1 つ上
FOLDERS = ["保管庫", "店舗", "催事", "広告", "写真", "下書き", "完成品", "東日本", "西日本", "春の特集", "秋の特集", "取材"]


def _br_pair(ctx, fam):
    r = ctx.rng
    p = r.sample(FOLDERS, 4)
    q = [p[0], p[2], p[1], p[3]]
    shared = {"app": "写真の保管庫", "files": [f"IMG_{r.randint(1000, 9999)}.jpg" for _ in range(6)], "names": p}
    return {"shared": shared, "variants": [{"path": p}, {"path": q}],
            "question": "いま中身を見ているフォルダの、すぐ上の階層にあるフォルダはどれか", "options": [(x, f"「{x}」") for x in p], "tags": []}


def _br_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, f["path"][-1])
    x = X(90)
    for k, name in enumerate(f["path"]):
        last = k == len(f["path"]) - 1
        c.text((x, Y(116)), name, 16, None if last else c.accent)
        x += c.text_w(name, 16) + S(c, 12)
        if not last:
            c.text((x, Y(116)), ">", 16, c.theme["sub"])
            x += S(c, 24)
    line(c, [X(84), Y(150), X(876), Y(150)])
    for k, fn in enumerate(sh["files"]):
        x0, y0 = 100 + 258 * (k % 3), 170 + 156 * (k // 3)
        c.d.rectangle([X(x0), Y(y0), X(x0 + 220), Y(y0 + 104)], fill=blend(c.theme["panel"], c.accent, 0.12 + 0.08 * k))
        c.text((X(x0), Y(y0 + 112)), fn, 14, c.theme["sub"])
    return [c]


reg("dx_sc_breadcrumb_parent", "screen", "choice", _br_pair, lambda f, s: f["path"][-2], _br_render,
    "階層の道すじの表示から、現在地の 1 つ上を読む")


# ================================================================ 画面認識 5: 工程の帯が重なっているか
GANTT = ["基礎", "配管", "電気", "内装", "外壁", "清掃"]


def _ga_pair(ctx, fam):
    r = ctx.rng
    names = r.sample(GANTT, 4)
    s1 = r.randint(1, 4)
    e1 = s1 + r.randint(1, 3)
    ln = r.randint(1, 3)
    ov = r.choice([0, 0, 1])
    gap = r.choice([1, 1, 2])
    bars = {n: [s, s + r.randint(1, 4)] for n, s in ((n, r.randint(1, 8)) for n in names)}
    i, j = pick2(r, range(4))
    a, b = names[i], names[j]
    va, vb = dict(bars), dict(bars)
    for v, s2 in ((va, e1 - ov), (vb, e1 + gap)):
        v[a], v[b] = [s1, e1], [s2, s2 + ln]
    shared = {"app": "改装の工程表", "names": names, "a": a, "b": b}
    return {"shared": shared, "variants": [{"bars": va}, {"bars": vb}],
            "question": noul_q(f"工程表で、「{a}」と「{b}」を同じ週に行う予定があるか", f"工程表で、「{a}」と「{b}」の週は1つも重なっていないか"),
            "tags": []}


def _ga_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "工程表（数字は週）", y1=420)
    x0, w = 200, 54
    for k in range(13):
        line(c, [X(x0 + w * k), Y(140), X(x0 + w * k), Y(396)], width=1)
        if k < 12:
            ctext(c, X(x0 + w * k + w / 2), Y(114), str(k + 1), 14, c.theme["sub"])
    for i, n in enumerate(sh["names"]):
        y = 152 + 62 * i
        c.text((X(90), Y(y + 6)), n, 17)
        s, e = f["bars"][n]
        c.d.rectangle([X(x0 + w * (s - 1)), Y(y), X(x0 + w * e), Y(y + 36)], fill=[c.accent, GREEN, AMBER, GREY][i])
    return [c]


def _ga_truth(f, sh):
    (s1, e1), (s2, e2) = f["bars"][sh["a"]], f["bars"][sh["b"]]
    return max(s1, s2) <= min(e1, e2)


reg("dx_sc_gantt_overlap", "screen", "noul", _ga_pair, _ga_truth, _ga_render, "工程表の 2 本の帯の期間に共通の週があるか（区間の重なり）")


# ================================================================ 画面認識 6: 組織図の線をたどる
def _or_pair(ctx, fam):
    r = ctx.rng
    p = people(r, 9)
    t = r.choice([1, 3])
    left = 0 if t == 1 else 1
    boss = [0, 0, 1, 1, 2]
    va, vb = list(boss), list(boss)
    va[t], vb[t] = left, left + 1
    shared = {"app": "体制図", "top": p[0], "mid": p[1:4], "low": p[4:9], "t": t}
    return {"shared": shared, "variants": [{"boss": va}, {"boss": vb}],
            "question": f"体制図の線をたどると、{shared['low'][t]}さんのすぐ上にいる人はだれか",
            "options": [(x, f"{x}さん") for x in p[:4]], "tags": []}


def _or_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "体制図")
    mx, lx = [200, 480, 760], [140, 310, 480, 650, 820]
    lines = [((480, 168), (x, 236)) for x in mx] + [((mx[b], 284), (lx[i], 390)) for i, b in enumerate(f["boss"])]
    for (xa, ya), (xb, yb) in lines:
        line(c, [X(xa), Y(ya), X(xb), Y(yb)], c.theme["sub"], 3)

    def box(cx, y, name, w):
        c.d.rounded_rectangle([X(cx - w / 2), Y(y), X(cx + w / 2), Y(y + 48)], radius=S(c, 6), fill=c.theme["panel"],
                              outline=c.accent, width=2)
        ctext(c, X(cx), Y(y + 13), name, 15)

    box(480, 120, sh["top"], 180)
    for x, n in zip(mx, sh["mid"]):
        box(x, 236, n, 180)
    for x, n in zip(lx, sh["low"]):
        box(x, 390, n, 146)
    return [c]


reg("dx_sc_org_parent", "screen", "choice", _or_pair, lambda f, s: s["mid"][f["boss"][s["t"]]], _or_render,
    "図の線をたどって、つながっている 1 つ上の人を読む")


# ================================================================ 画面認識 7: 針の時計
def _ck(h, m):
    return f"{h}:{m:02d}"


def _cl_pair(ctx, fam):
    r = ctx.rng
    while True:
        h, m = r.randint(1, 12), r.randrange(0, 60, 5)
        sw = ((m // 5) or 12, (h % 12) * 5)  # 長針と短針を取り違えた読み
        opts = {(h, m), sw, (h % 12 + 1, m), (h, (m + 30) % 60)}
        if len(opts) == 4:
            break
    shared = {"app": "待合室の案内板", "opts": sorted(opts), "room": r.randint(1, 9)}
    return {"shared": shared, "variants": [{"h": h, "m": m}, {"h": sw[0], "m": sw[1]}],
            "question": "案内板の時計の針は、何時何分を指しているか", "options": [(_ck(*o), f"{o[0]}時{o[1]}分") for o in sorted(opts)],
            "tags": ["digits"]}


def _cl_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, f"第{sh['room']}待合室")
    cx, cy, R = X(480), Y(300), S(c, 165)
    c.d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=c.theme["text"], width=max(2, S(c, 4)))
    for k in range(60):
        a = math.radians(6 * k)
        r0 = R * (0.9 if k % 5 == 0 else 0.95)
        line(c, [cx + r0 * math.sin(a), cy - r0 * math.cos(a), cx + R * 0.98 * math.sin(a), cy - R * 0.98 * math.cos(a)],
             c.theme["text"], 3 if k % 5 == 0 else 1)
    for k in range(1, 13):
        a = math.radians(30 * k)
        ctext(c, cx + R * 0.77 * math.sin(a), cy - R * 0.77 * math.cos(a) - S(c, 10), str(k), 17)
    for ang, ln, w in ((30 * (f["h"] % 12) + f["m"] / 2, 0.46, 10), (6 * f["m"], 0.82, 4)):
        a = math.radians(ang)
        line(c, [cx, cy, cx + R * ln * math.sin(a), cy - R * ln * math.cos(a)], c.theme["text"], w)
    c.d.ellipse([cx - S(c, 8), cy - S(c, 8), cx + S(c, 8), cy + S(c, 8)], fill=c.theme["text"])
    c.texts.append(f"針 {f['h']}:{f['m']:02d}")  # 針は文字で描かないので、族と内容の鍵に時刻を残す
    return [c]


reg("dx_sc_analog_clock", "screen", "choice", _cl_pair, lambda f, s: _ck(f["h"], f["m"]), _cl_render,
    "長針と短針の角度から時刻を読む")


# ================================================================ 画面認識 8: ○×表の行と列の交点
PM_R = ["受付係", "調理係", "配達係", "会計係"]
PM_C = ["鍵の貸出", "返金", "在庫の修正", "名簿の閲覧"]


def _pm_pair(ctx, fam):
    r = ctx.rng
    grid = [[r.random() < 0.5 for _ in PM_C] for _ in PM_R]
    i, j = r.randrange(4), r.randrange(4)
    va, vb = [list(x) for x in grid], [list(x) for x in grid]
    va[i][j], vb[i][j] = True, False
    shared = {"app": "係ごとの担当表", "i": i, "j": j}
    return {"shared": shared, "variants": [{"grid": va}, {"grid": vb}],
            "question": noul_q(f"担当表によると、{PM_R[i]}は「{PM_C[j]}」を任されているか",
                               f"担当表によると、「{PM_C[j]}」は{PM_R[i]}の担当から外れているか"), "tags": ["table"]}


def _pm_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "係ごとの担当表（○ = 任されている、× = 任されていない）", y1=440)
    for j, n in enumerate(PM_C):
        ctext(c, X(310 + 150 * j), Y(126), n, 15, c.theme["sub"])
    for i, n in enumerate(PM_R):
        y = 164 + 64 * i
        line(c, [X(84), Y(y), X(876), Y(y)], width=1)
        c.text((X(96), Y(y + 20)), n, 17)
        for j in range(4):
            ctext(c, X(310 + 150 * j), Y(y + 18), "○" if f["grid"][i][j] else "×", 20)
    return [c]


reg("dx_sc_matrix_cell", "screen", "noul", _pm_pair, lambda f, s: f["grid"][s["i"]][s["j"]], _pm_render,
    "○×表で、指定された行と列の交点を読む")


# ================================================================ 画面認識 9: いちばん手前のウィンドウ
WINS = ["電卓", "地図", "予定表", "名刺入れ", "録音", "辞書", "天気"]


def _wf_pair(ctx, fam):
    r = ctx.rng
    names = r.sample(WINS, 3)
    o = r.sample(range(3), 3)
    k = r.choice([0, 1])
    o2 = list(o)
    o2[2], o2[k] = o2[k], o2[2]
    shared = {"app": "作業机の画面", "names": names}
    return {"shared": shared, "variants": [{"order": o}, {"order": o2}],
            "question": "重なり合った3つの小窓のうち、ほかに隠されず最前面にあるのはどれか", "options": [(n, f"「{n}」の小窓") for n in names],
            "tags": []}


def _wf_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    c.chrome("")
    col = [blend(c.theme["panel"], x, 0.18) for x in (c.accent, AMBER, GREEN)]
    for k in f["order"]:  # 奥から手前へ描く
        x, y = 90 + 145 * k, 78 + 68 * k  # 両端の 2 枚も大きく重なる（どの順でも手前が分かる）
        c.d.rectangle([c.X(x), c.Y(y), c.X(x + 400), c.Y(y + 256)], fill=col[k], outline=c.theme["text"], width=3)
        c.d.rectangle([c.X(x), c.Y(y), c.X(x + 400), c.Y(y + 38)], fill=blend(col[k], c.theme["text"], 0.18),
                      outline=c.theme["text"], width=3)
        n = sh["names"][k]
        c.text((c.X(x + 388) - c.text_w(n, 16), c.Y(y + 8)), n, 16)  # 題名は右端（どの重なり方でも見える）
    return [c]


reg("dx_sc_window_front", "screen", "choice", _wf_pair, lambda f, s: s["names"][f["order"][-1]], _wf_render,
    "重なりの隠れ方から、最前面のウィンドウを読む")


# ================================================================ 状態変化 1: 一覧から消えた項目
GOODS = ["脚立", "延長コード", "投光器", "養生シート", "台車", "拡声器", "折りたたみ机", "発電機", "寝袋"]


def _rm_pair(ctx, fam):
    r = ctx.rng
    g = r.sample(GOODS, 5)
    a, b = pick2(r, range(5))
    shared = {"app": "貸出中の備品", "before": g, "days": [f"{r.randint(1, 12)}月{r.randint(1, 28)}日" for _ in g]}
    return {"shared": shared, "variants": [{"after": [x for x in g if x != g[a]]}, {"after": [x for x in g if x != g[b]]}],
            "question": "1枚目にはあって2枚目にはない備品はどれか", "options": [(x, f"「{x}」") for x in g], "tags": ["state_change"]}


def _rm_truth(f, sh):
    gone = [x for x in sh["before"] if x not in f["after"]]
    if len(gone) != 1:
        raise ValueError("消えた項目が 1 つでない")
    return gone[0]


def _rm_render(seed, fonts, f, sh):
    out = []
    due = dict(zip(sh["before"], sh["days"]))
    for items in (sh["before"], f["after"]):
        c = canvas(seed, fonts, two=True, app=sh["app"])
        X, Y = frame(c, "貸出中の備品", y1=470)
        for i, n in enumerate(items):
            y = 118 + 66 * i
            c.text((X(100), Y(y)), n, 18)
            c.text((X(560), Y(y)), f"返す日 {due[n]}", 15, c.theme["sub"])
            line(c, [X(84), Y(y + 44), X(876), Y(y + 44)], width=1)
        out.append(c)
    return out


reg("dx_st_item_removed", "state_change", "choice", _rm_pair, _rm_truth, _rm_render, "2 枚の一覧の差から、消えた項目を見つける")


# ================================================================ 状態変化 2: カードが移った先の列
LANES = ["受付", "修理中", "検品", "引き渡し"]


def _kb_pair(ctx, fam):
    r = ctx.rng
    cards = r.sample(["自転車", "扇風機", "炊飯器", "腕時計", "かばん", "ラジオ", "傘"], 5)
    pos = [r.randrange(4) for _ in cards]
    t = r.randrange(5)
    a, b = r.sample([x for x in range(4) if x != pos[t]], 2)
    shared = {"app": "修理の進行板", "cards": cards, "before": pos, "t": t}
    mv = lambda d: [d if i == t else p for i, p in enumerate(pos)]  # noqa: E731
    return {"shared": shared, "variants": [{"after": mv(a)}, {"after": mv(b)}],
            "question": f"「{cards[t]}」の札は、2枚目ではどの列へ移されているか", "options": [(x, f"「{x}」の列") for x in LANES],
            "tags": ["state_change"]}


def _kb_render(seed, fonts, f, sh):
    out = []
    for pos in (sh["before"], f["after"]):
        c = canvas(seed, fonts, two=True, app=sh["app"])
        X, Y = frame(c, "修理の進行板", y1=560 if c.h / c.s > 610 else 530)
        for k, lane in enumerate(LANES):
            x = 84 + 200 * k
            c.d.rectangle([X(x), Y(112), X(x + 188), Y(520)], fill=blend(c.theme["panel"], GREY, 0.22))
            ctext(c, X(x + 94), Y(120), lane, 16)
            for n, i in enumerate([i for i, p in enumerate(pos) if p == k]):
                y = 156 + 72 * n
                c.d.rounded_rectangle([X(x + 10), Y(y), X(x + 178), Y(y + 60)], radius=S(c, 6), fill=c.theme["panel"],
                                      outline=c.theme["sub"], width=2)
                ctext(c, X(x + 94), Y(y + 18), sh["cards"][i], 16)
        out.append(c)
    return out


reg("dx_st_card_lane", "state_change", "choice", _kb_pair, lambda f, s: LANES[f["after"][s["t"]]], _kb_render,
    "指定された札が移った先の列を、板の上の位置で読む")


# ================================================================ 状態変化 3: 順番が上がった項目
def _rk_pair(ctx, fam):
    r = ctx.rng
    songs = r.sample(["朝の光", "海の道", "雪の町", "風の歌", "星の駅", "森の声", "雨の庭"], 4)
    a, b = pick2(r, range(3))

    def swap(i):
        o = list(songs)
        o[i], o[i + 1] = o[i + 1], o[i]
        return o

    shared = {"app": "演奏する曲の順番", "before": songs, "min": [f"{r.randint(2, 6)}分" for _ in songs]}
    return {"shared": shared, "variants": [{"after": swap(a)}, {"after": swap(b)}],
            "question": "2枚目で、1枚目よりも早い順番に繰り上がった曲はどれか", "options": [(x, f"「{x}」") for x in songs],
            "tags": ["state_change"]}


def _rk_truth(f, sh):
    up = [x for x in sh["before"] if f["after"].index(x) < sh["before"].index(x)]
    if len(up) != 1:
        raise ValueError("繰り上がった曲が 1 つでない")
    return up[0]


def _rk_render(seed, fonts, f, sh):
    out = []
    mins = dict(zip(sh["before"], sh["min"]))
    for items in (sh["before"], f["after"]):
        c = canvas(seed, fonts, two=True, app=sh["app"])
        X, Y = frame(c, "演奏する曲の順番", y1=440)
        for i, n in enumerate(items):
            y = 124 + 74 * i
            c.d.ellipse([X(100), Y(y), X(140), Y(y + 40)], outline=c.accent, width=3)
            ctext(c, X(120), Y(y + 8), str(i + 1), 17)
            c.text((X(170), Y(y + 6)), n, 19)
            c.text((X(720), Y(y + 8)), mins[n], 16, c.theme["sub"])
        out.append(c)
    return out


reg("dx_st_rank_up", "state_change", "choice", _rk_pair, _rk_truth, _rk_render, "2 枚の並び順を比べ、順番が繰り上がった項目を見つける")


# ================================================================ 状態変化 4: 増えたか減ったか
CT = ["駐輪場", "駐車場", "会議棟"]


def _ct_pair(ctx, fam):
    r = ctx.rng
    n0 = [r.randint(12, 88) for _ in CT]
    n1 = [max(1, n + r.choice([-9, -2, 0, 3, 10])) for n in n0]
    t = r.randrange(3)
    d = r.choice([1, 2, 9, 10])
    val = {"up": n0[t] + d, "down": n0[t] - d, "same": n0[t]}
    ka, kb = pick2(r, val)
    mk = lambda k: [val[k] if i == t else n for i, n in enumerate(n1)]  # noqa: E731
    shared = {"app": "利用中の数の案内", "before": n0, "t": t}
    return {"shared": shared, "variants": [{"after": mk(ka)}, {"after": mk(kb)}],
            "question": f"「{CT[t]}」の利用中の数は、1枚目と比べて2枚目でどうなったか",
            "options": [("up", "多くなった"), ("down", "少なくなった"), ("same", "同じまま")], "tags": ["state_change", "digits"]}


def _ct_truth(f, sh):
    d = f["after"][sh["t"]] - sh["before"][sh["t"]]
    return "up" if d > 0 else "down" if d < 0 else "same"


def _ct_render(seed, fonts, f, sh):
    out = []
    for ns in (sh["before"], f["after"]):
        c = canvas(seed, fonts, two=True, app=sh["app"])
        X, Y = frame(c, "利用中の数", y1=360)
        for i, (n, v) in enumerate(zip(CT, ns)):
            x = 90 + 268 * i
            c.d.rounded_rectangle([X(x), Y(126), X(x + 244), Y(320)], radius=S(c, 10), outline=c.theme["border"], width=2)
            ctext(c, X(x + 122), Y(146), n, 18, c.theme["sub"])
            ctext(c, X(x + 122), Y(204), str(v), 46)
        out.append(c)
    return out


reg("dx_st_count_trend", "state_change", "choice", _ct_pair, _ct_truth, _ct_render, "指定された数の増減の向きを、2 枚の数字の大小で決める")


# ================================================================ 状態変化 5: 当番が入れ替わった 2 つの曜日
DAYS = ["月曜", "火曜", "水曜", "木曜", "金曜"]


def _sw_pair(ctx, fam):
    r = ctx.rng
    ps = people(r, 5)
    combos = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    opts = r.sample(combos, 4)

    def swap(ij):
        o = list(ps)
        o[ij[0]], o[ij[1]] = o[ij[1]], o[ij[0]]
        return o

    nm = lambda ij: f"{DAYS[ij[0]]}と{DAYS[ij[1]]}"  # noqa: E731
    shared = {"app": "鍵当番の表", "before": ps}
    return {"shared": shared, "variants": [{"after": swap(opts[0])}, {"after": swap(opts[1])}],
            "question": "鍵当番の人が互いに入れ替わったのは、どの曜日とどの曜日か", "options": [(nm(o), nm(o)) for o in sorted(opts)],
            "tags": ["state_change", "table"]}


def _sw_truth(f, sh):
    d = [DAYS[i] for i in range(5) if sh["before"][i] != f["after"][i]]
    if len(d) != 2:
        raise ValueError("入れ替わりが 2 日でない")
    return f"{d[0]}と{d[1]}"


def _sw_render(seed, fonts, f, sh):
    out = []
    for ps in (sh["before"], f["after"]):
        c = canvas(seed, fonts, two=True, app=sh["app"])
        X, Y = frame(c, "今週の鍵当番", y1=470)
        for i, (d, p) in enumerate(zip(DAYS, ps)):
            y = 120 + 66 * i
            c.d.rectangle([X(90), Y(y), X(230), Y(y + 48)], fill=blend(c.theme["panel"], c.accent, 0.18))
            ctext(c, X(160), Y(y + 12), d, 17)
            c.text((X(270), Y(y + 12)), p, 18)
        out.append(c)
    return out


reg("dx_st_duty_swap", "state_change", "choice", _sw_pair, _sw_truth, _sw_render, "2 枚の表を照らし、互いに入れ替わった 2 か所の組を見つける")


# ================================================================ 状態変化 6: 2 枚の間にたった時間
def _el_pair(ctx, fam):
    r = ctx.rng
    ds = r.sample([8, 15, 25, 35, 50, 65, 80], 4)
    m0 = r.randint(8, 19) * 60 + r.randint(35, 58)  # 時をまたぐことが多い
    shared = {"app": "窯の見張り", "t0": m0, "temp": r.randint(60, 98) * 10, "no": r.randint(1, 6)}
    return {"shared": shared, "variants": [{"t1": m0 + ds[0]}, {"t1": m0 + ds[1]}],
            "question": "1枚目を撮ってから2枚目を撮るまでに、何分たっているか", "options": [(str(d), f"{d}分") for d in sorted(ds)],
            "tags": ["state_change", "digits"]}


def _el_render(seed, fonts, f, sh):
    out = []
    for t in (sh["t0"], f["t1"]):
        c = canvas(seed, fonts, two=True, app=sh["app"])
        X, Y = frame(c, f"{sh['no']}号窯", y1=400)
        c.text((X(100), Y(130)), "現在の時刻", 16, c.theme["sub"])
        c.text((X(100), Y(160)), f"{t // 60}:{t % 60:02d}", 50)
        c.text((X(100), Y(270)), "窯の温度", 16, c.theme["sub"])
        c.text((X(100), Y(300)), f"{sh['temp']} 度", 28)
        out.append(c)
    return out


reg("dx_st_elapsed", "state_change", "choice", _el_pair, lambda f, s: str(f["t1"] - s["t0"]), _el_render,
    "2 枚に写った時刻の差を計算する（時をまたぐ引き算）")


# ================================================================ 状態変化 7: 印が動いた向き
DIRS = {"up": ("上", 0, -1), "down": ("下", 0, 1), "left": ("左", -1, 0), "right": ("右", 1, 0)}


def _mv_pair(ctx, fam):
    r = ctx.rng
    x, y = r.randint(2, 5), r.randint(1, 3)
    a, b = pick2(r, DIRS)
    to = lambda k: [x + DIRS[k][1], y + DIRS[k][2]]  # noqa: E731
    near = {(x, y)} | {tuple(to(k)) for k in DIRS}
    walls = r.sample([(i, j) for i in range(8) for j in range(5) if (i, j) not in near], 7)
    shared = {"app": "掃除ロボットの見取り図", "p0": [x, y], "walls": [list(w) for w in sorted(walls)]}
    return {"shared": shared, "variants": [{"p1": to(a)}, {"p1": to(b)}],
            "question": "見取り図の丸い印は、1枚目の位置から見てどちらへ動いたか", "options": [(k, f"{v[0]}へ動いた") for k, v in DIRS.items()],
            "tags": ["state_change"]}


def _mv_truth(f, sh):
    dx, dy = f["p1"][0] - sh["p0"][0], f["p1"][1] - sh["p0"][1]
    if (dx == 0) == (dy == 0):
        raise ValueError("縦横どちらか一方だけに動く")
    return ("right" if dx > 0 else "left") if dx else ("down" if dy > 0 else "up")


def _mv_render(seed, fonts, f, sh):
    out = []
    for p in (sh["p0"], f["p1"]):
        c = canvas(seed, fonts, two=True, app=sh["app"])
        X, Y = frame(c, "見取り図", y1=530)
        for i in range(8):
            for j in range(5):
                box = [X(150 + 82 * i), Y(112 + 80 * j), X(150 + 82 * (i + 1)), Y(112 + 80 * (j + 1))]
                c.d.rectangle(box, outline=c.theme["border"], width=2,
                              fill=blend(c.theme["panel"], c.theme["text"], 0.45) if [i, j] in sh["walls"] else c.theme["panel"])
        cx, cy, q = X(150 + 82 * p[0] + 41), Y(112 + 80 * p[1] + 40), S(c, 26)
        c.d.ellipse([cx - q, cy - q, cx + q, cy + q], fill=c.accent, outline=WHITE, width=2)
        c.texts.append(f"印 {p[0]},{p[1]} / " + " ".join(f"{i},{j}" for i, j in sh["walls"]))
        out.append(c)
    return out


reg("dx_st_move_direction", "state_change", "choice", _mv_pair, _mv_truth, _mv_render, "図の上の印の位置を比べ、動いた向きを答える")


# ================================================================ 状態変化 8: 新しく届いた発言の主
SAYS = ["雨なので集合を早めます", "鍵は管理室に預けました", "飲み物は足りています", "看板を立て終えました", "受付の列が延びています",
        "予備の電池はありますか", "先に机を並べておきます"]


def _ch_pair(ctx, fam):
    r = ctx.rng
    ps = [x.split()[0] for x in people(r, 4)]
    says = r.sample(SAYS, 4)
    who3 = [r.choice(ps) for _ in range(3)]
    a, b = pick2(r, ps)
    shared = {"app": "会場係の連絡", "names": ps, "log": [list(t) for t in zip(who3, says[:3])], "new": says[3]}
    return {"shared": shared, "variants": [{"by": a}, {"by": b}],
            "question": "1枚目の後に加わった発言は、だれが書いたものか", "options": [(p, f"{p}さん") for p in ps], "tags": ["state_change"]}


def _ch_render(seed, fonts, f, sh):
    out = []
    for log in (sh["log"], sh["log"] + [[f["by"], sh["new"]]]):
        c = canvas(seed, fonts, two=True, app=sh["app"])
        X, Y = frame(c, f"会場係（{'・'.join(sh['names'])}）", y1=530)
        for i, (p, s) in enumerate(log):
            y = 116 + 98 * i
            c.d.ellipse([X(96), Y(y + 8), X(136), Y(y + 48)], fill=blend(c.theme["panel"], c.theme["sub"], 0.6))
            c.text((X(154), Y(y)), p, 15, c.theme["sub"])
            c.d.rounded_rectangle([X(154), Y(y + 26), X(700), Y(y + 72)], radius=S(c, 10), fill=blend(c.theme["panel"], c.accent, 0.14))
            c.text((X(170), Y(y + 37)), s, 16)
        out.append(c)
    return out


reg("dx_st_new_message", "state_change", "choice", _ch_pair, lambda f, s: f["by"], _ch_render, "2 枚目で増えた発言を見つけ、その書き手を読む")


# ================================================================ 操作判断 1: 目的の番号があるページへ
def _pg_pair(ctx, fam):
    r = ctx.rng
    pages, per, step = 7, 5, r.choice([2, 3, 4])
    n0 = r.randint(200, 700)
    nums = [n0 + step * k for k in range(pages * per)]
    tp = r.randint(1, pages - 2)
    target = nums[tp * per + r.randrange(per)]
    page = {"next": r.randint(0, tp - 1), "prev": r.randint(tp + 1, pages - 1), "here": tp}
    ka, kb = pick2(r, page)
    shared = {"app": "会員証の一覧", "nums": nums, "per": per, "target": target}
    return {"shared": shared, "variants": [{"page": page[ka]}, {"page": page[kb]}],
            "question": f"会員証の番号 {target} を開きたい。番号は小さい順に並んでいる。画面を見て、次にする操作はどれか",
            "options": [("next", "後ろのページへ進む"), ("prev", "前のページへ戻る"), ("here", "このページの中の行を開く")],
            "tags": ["action", "digits"]}


def _pg_truth(f, sh):
    here = sh["nums"][f["page"] * sh["per"]:(f["page"] + 1) * sh["per"]]
    return "prev" if sh["target"] < here[0] else "next" if sh["target"] > here[-1] else "here"


def _pg_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "会員証の一覧（番号順）")
    per = sh["per"]
    for i, n in enumerate(sh["nums"][f["page"] * per:(f["page"] + 1) * per]):
        y = 118 + 60 * i
        c.text((X(100), Y(y)), f"番号 {n}", 18)
        c.button([X(740), Y(y - 4), X(860), Y(y + 32)], "開く", c.theme["panel"], fg=c.theme["text"], outline=c.theme["border"])
        line(c, [X(84), Y(y + 44), X(876), Y(y + 44)], width=1)
    ctext(c, X(480), Y(444), f"{f['page'] + 1} / {len(sh['nums']) // per} ページ", 16)
    c.button([X(250), Y(436), X(360), Y(472)], "前へ", c.accent)
    c.button([X(600), Y(436), X(710), Y(472)], "次へ", c.accent)
    return [c]


reg("dx_ac_page_jump", "action", "choice", _pg_pair, _pg_truth, _pg_render, "見えている番号の範囲と目的の番号を比べ、進む・戻る・開くを選ぶ")


# ================================================================ 操作判断 2: 文字を打つとどこに入るか
FC = [("品名", ["木の椅子", "丸い机", "白い棚"]), ("大きさ", ["幅60センチ", "幅90センチ", "高さ70センチ"]), ("置き場所", ["2階の廊下", "玄関の横", "地下の倉庫"]),
      ("引き取りの希望日", ["来週の火曜", "月末", "いつでも"])]


def _fc_pair(ctx, fam):
    r = ctx.rng
    a, b = pick2(r, range(4))
    e = r.choice([None, *[x for x in range(4) if x not in (a, b)]])
    shared = {"app": "不用品の受付", "vals": [r.choice(v) for _k, v in FC], "err": e}
    return {"shared": shared, "variants": [{"focus": a}, {"focus": b}],
            "question": "このままキーボードで文字を打つと、どの欄に入力されるか", "options": [(k, f"「{k}」の欄") for k, _v in FC], "tags": ["action"]}


def _fc_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "不用品の受付")
    for i, (lab, _v) in enumerate(FC):
        y = 108 + 94 * i
        on, err = i == f["focus"], i == sh["err"]
        c.text((X(100), Y(y)), lab, 15, c.theme["sub"])
        c.d.rounded_rectangle([X(100), Y(y + 24), X(560), Y(y + 64)], radius=S(c, 5), fill=c.theme["panel"],
                              outline=c.accent if on else RED if err else c.theme["border"], width=max(4, S(c, 4)) if on else 2)
        c.text((X(114), Y(y + 33)), sh["vals"][i], 16)
        if on:  # 点滅する縦棒（文字を打つ位置）
            x = X(114) + c.text_w(sh["vals"][i], 16) + S(c, 5)
            c.d.line([x, Y(y + 31), x, Y(y + 57)], fill=c.theme["text"], width=max(2, S(c, 2)))
        if err:
            c.text((X(576), Y(y + 34)), "あとで確認が必要です", 14, RED)
    c.texts.append(f"入力の位置 {f['focus']}")
    return [c]


reg("dx_ac_typing_target", "action", "choice", _fc_pair, lambda f, s: FC[f["focus"]][0], _fc_render,
    "枠の強調と縦棒から、キー入力を受ける欄を決める（赤い注意書きは無関係）")


# ================================================================ 操作判断 3: 個数をあと何回動かすか
QS = {2: ("plus2", "「＋」を2回押す"), 1: ("plus1", "「＋」を1回押す"), -1: ("minus1", "「−」を1回押す"), 0: ("go", "個数は変えずに「かごへ」を押す")}


def _qt_pair(ctx, fam):
    r = ctx.rng
    goal = r.randint(3, 14)
    a, b = pick2(r, QS)
    shared = {"app": "苗の注文", "goal": goal, "item": r.choice(["トマトの苗", "なすの苗", "きゅうりの苗", "しその苗"]), "stock": r.randint(20, 60)}
    return {"shared": shared, "variants": [{"n": goal - a}, {"n": goal - b}],
            "question": f"{shared['item']}をちょうど{goal}株だけ注文したい。画面の状態から続けて行う操作はどれか",
            "options": [QS[k] for k in (2, 1, -1, 0)], "tags": ["action", "digits"]}


def _qt_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, sh["item"], y1=400)
    c.d.ellipse([X(110), Y(130), X(290), Y(310)], fill=blend(c.theme["panel"], GREEN, 0.5))
    c.text((X(340), Y(130)), f"残り {sh['stock']} 株（1回押すと1株ずつ変わります）", 15, c.theme["sub"])
    c.button([X(340), Y(180), X(396), Y(232)], "−", c.theme["panel"], fg=c.theme["text"], outline=c.theme["sub"])
    ctext(c, X(450), Y(190), str(f["n"]), 26)
    c.button([X(504), Y(180), X(560), Y(232)], "＋", c.theme["panel"], fg=c.theme["text"], outline=c.theme["sub"])
    c.button([X(340), Y(270), X(560), Y(318)], "かごへ", c.accent)
    return [c]


reg("dx_ac_quantity_steps", "action", "choice", _qt_pair, lambda f, s: QS[s["goal"] - f["n"]][0], _qt_render,
    "目標の数と今の数の差から、押すボタンと回数を決める")


# ================================================================ 操作判断 4: 前面の窓が操作をふさいでいるか
def _mo_pair(ctx, fam):
    r = ctx.rng
    shared = {"app": "図書の検索", "msg": r.choice(["書庫の整理のお知らせ", "新しい棚のお知らせ", "休館日のお知らせ"]),
              "words": r.choice(["川の生き物", "紙の歴史", "星座の本", "郷土の料理"]), "n": r.randint(3, 80)}
    return {"shared": shared, "variants": [{"modal": False}, {"modal": True}],
            "question": noul_q("ほかの操作をはさまずに、すぐ「さがす」を押せるか", "「さがす」を押すより先に、閉じなければならないものがあるか"),
            "tags": ["action"]}


def _mo_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "図書の検索")
    c.d.rounded_rectangle([X(100), Y(124), X(640), Y(170)], radius=S(c, 6), outline=c.theme["border"], width=2)
    c.text((X(116), Y(136)), sh["words"], 17)
    c.button([X(660), Y(124), X(780), Y(170)], "さがす", c.accent)
    c.text((X(100), Y(196)), f"前回の結果 {sh['n']} 冊", 15, c.theme["sub"])
    if f["modal"]:
        from PIL import Image
        dim = Image.new("RGB", c.img.size, (0, 0, 0))
        c.img.paste(Image.blend(c.img, dim, 0.55))
        box = [240, 190, 720, 400]
    else:
        box = [100, 400, 860, 480]
    c.d.rounded_rectangle([X(box[0]), Y(box[1]), X(box[2]), Y(box[3])], radius=S(c, 10), fill=c.theme["panel"],
                          outline=c.theme["sub"], width=2)
    if f["modal"]:
        c.text((X(270), Y(214)), sh["msg"], 19)
        c.text((X(270), Y(256)), "この窓を閉じるまで、後ろの画面は使えません", 14, c.theme["sub"])
        c.button([X(580), Y(330), X(690), Y(372)], "閉じる", c.accent)
    else:
        c.text((X(124), Y(414)), sh["msg"], 17)
        c.text((X(124), Y(444)), "この案内を出したままでも、検索は使えます", 14, c.theme["sub"])
    return [c]


reg("dx_ac_blocked_by_dialog", "action", "noul", _mo_pair, lambda f, s: not f["modal"], _mo_render,
    "前面の窓が後ろの操作をふさいでいるか、邪魔をしない案内か")


# ================================================================ 操作判断 5: 仕分けの決まりで入れ先を決める
DEST_KIND = ["領収書", "図面", "名簿", "見本の写真"]
DEST_BOX = ["青の棚", "赤の棚", "緑の棚", "白の棚"]


def _ds_pair(ctx, fam):
    r = ctx.rng
    boxes = r.sample(DEST_BOX, 4)
    a, b = pick2(r, range(4))
    shared = {"app": "書類の仕分け台", "map": dict(zip(DEST_KIND, boxes)), "no": r.randint(100, 999), "who": people(r, 1)[0]}
    return {"shared": shared, "variants": [{"kind": DEST_KIND[a]}, {"kind": DEST_KIND[b]}],
            "question": "画面の仕分け表に従うと、届いた書類はどの棚へ入れることになるか", "options": [(x, x) for x in DEST_BOX], "tags": ["action"]}


def _ds_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "書類の仕分け台")
    c.text((X(100), Y(112)), "仕分け表", 16, c.theme["sub"])
    for i, (k, b) in enumerate(sh["map"].items()):
        y = 146 + 56 * i
        c.text((X(110), Y(y)), k, 17)
        c.text((X(270), Y(y)), "→", 17, c.theme["sub"])
        c.text((X(320), Y(y)), b, 17)
        line(c, [X(100), Y(y + 38), X(450), Y(y + 38)], width=1)
    c.d.rectangle([X(530), Y(116), X(850), Y(460)], fill=blend(c.theme["panel"], c.theme["bg"], 0.6), outline=c.theme["sub"], width=2)
    c.text((X(552), Y(132)), "届いた書類", 15, c.theme["sub"])
    ctext(c, X(690), Y(200), f["kind"], 26)
    ctext(c, X(690), Y(280), f"受付 {sh['no']}", 15)
    ctext(c, X(690), Y(316), f"差出人 {sh['who']}", 15)
    return [c]


reg("dx_ac_sorting_rule", "action", "choice", _ds_pair, lambda f, s: s["map"][f["kind"]], _ds_render,
    "届いた物の種類を読み、対応表を引いて行き先を決める")


# ================================================================ 操作判断 6: 使うべき名義になっているか
ACC = ["駅前店", "本町店", "港店", "山手店", "空港店"]


def _ab_pair(ctx, fam):
    r = ctx.rng
    ns = r.sample(ACC, 3)
    shared = {"app": "店のお知らせの投稿", "want": ns[0], "all": sorted(ns),
              "text": r.choice(["本日は{h}時に閉店します", "新しい味が{h}種類加わりました", "{h}日に朝市を開きます"]).format(h=r.randint(3, 20))}
    return {"shared": shared, "variants": [{"now": ns[0]}, {"now": ns[1]}],
            "question": noul_q(f"「{ns[0]}」の名義でお知らせを出したい。いまのまま「出す」を押せばよいか",
                               f"「{ns[0]}」の名義でお知らせを出したい。「出す」を押す前に名義を替える必要があるか"), "tags": ["action"]}


def _ab_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "お知らせを書く")
    c.text((X(100), Y(112)), "選べる名義: " + "、".join(sh["all"]), 14, c.theme["sub"])
    c.text((X(100), Y(146)), "投稿する名義", 15, c.theme["sub"])
    c.d.rounded_rectangle([X(230), Y(138), X(430), Y(176)], radius=S(c, 18), outline=c.accent, width=2)
    ctext(c, X(330), Y(146), f["now"], 16)
    c.d.rounded_rectangle([X(100), Y(196), X(860), Y(380)], radius=S(c, 6), outline=c.theme["border"], width=2)
    c.text((X(118), Y(214)), sh["text"], 17)
    c.button([X(740), Y(404), X(860), Y(450)], "出す", c.accent)
    return [c]


reg("dx_ac_posting_identity", "action", "noul", _ab_pair, lambda f, s: f["now"] == s["want"], _ab_render,
    "依頼された名義と、いま選ばれている名義が同じか")


# ================================================================ 操作判断 7: 足しても上限を超えないか
def _cp_pair(ctx, fam):
    r = ctx.rng
    limit = r.choice([100, 200, 250, 500])  # 0.1 MB 単位
    add = r.randint(12, limit // 3)
    ok, ng = limit - add - r.choice([0, 1, 4, 9]), limit - add + r.choice([1, 3, 8])
    shared = {"app": "荷物の写真を送る", "limit": limit, "add": add, "name": f"荷物_{r.randint(10, 99)}.jpg"}
    return {"shared": shared, "variants": [{"used": ok}, {"used": ng}],
            "question": noul_q("選んだ写真を、ほかの写真を外さずに追加できるか", "選んだ写真を追加するには、先にほかの写真を外す必要があるか"),
            "tags": ["action", "digits"]}


def _cp_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "写真を送る", y1=420)
    mb = lambda v: f"{v / 10:.1f} MB"  # noqa: E731
    for i, (lab, v) in enumerate([("1回に送れる合計", mb(sh["limit"])), ("すでに入れた写真の合計", mb(f["used"])),
                                  (f"選んだ写真（{sh['name']}）", mb(sh["add"]))]):
        y = 128 + 64 * i
        c.text((X(100), Y(y)), lab, 16, c.theme["sub"])
        c.text((X(520), Y(y - 2)), v, 20)
        line(c, [X(90), Y(y + 42), X(870), Y(y + 42)], width=1)
    c.button([X(100), Y(340), X(260), Y(386)], "追加する", c.accent)
    return [c]


reg("dx_ac_size_budget", "action", "noul", _cp_pair, lambda f, s: f["used"] + s["add"] <= s["limit"], _cp_render,
    "今の合計に足しても上限以内か（足し算と境界）")


# ================================================================ 操作判断 8: 取り戻す手段を選ぶ
RC = [("undo", "下に出ている「取り消す」を押す"), ("bin", "「捨てたもの」を開いて元の場所へ戻す"), ("ask", "管理人に控えからの復元を頼む")]


def _rc_pair(ctx, fam):
    r = ctx.rng
    n = r.randint(2, 9)
    st = {"undo": {"toast": True, "bin": n}, "bin": {"toast": False, "bin": n}, "ask": {"toast": False, "bin": 0}}
    a, b = pick2(r, st)
    shared = {"app": "共用の手帳", "pages": [f"{r.randint(1, 12)}月{r.randint(1, 28)}日の覚え書き" for _ in range(3)]}
    return {"shared": shared, "variants": [st[a], st[b]],
            "question": "うっかり捨てた覚え書きを取り戻したい。画面の「戻し方」に従うと、いま使う方法はどれか", "options": RC, "tags": ["action"]}


def _rc_truth(f, sh):
    return "undo" if f["toast"] else "bin" if f["bin"] > 0 else "ask"


def _rc_render(seed, fonts, f, sh):
    c = canvas(seed, fonts, app=sh["app"])
    X, Y = frame(c, "共用の手帳")
    c.text((X(90), Y(122)), "すべて", 16)
    c.text((X(90), Y(162)), f"捨てたもの（{f['bin']}）", 16)
    line(c, [X(280), Y(112), X(280), Y(480)])
    for i, p in enumerate(sh["pages"]):
        c.text((X(304), Y(122 + 38 * i)), p, 16)
    c.text((X(304), Y(260)), "戻し方", 15, c.theme["sub"])
    for i, s in enumerate(["1. 「取り消す」が出ている間は、それを押す", "2. 出ていなければ「捨てたもの」から戻す",
                           "3. 「捨てたもの」が0件なら、管理人に頼む"]):
        c.text((X(304), Y(288 + 30 * i)), s, 14)
    if f["toast"]:
        c.d.rounded_rectangle([X(304), Y(404), X(760), Y(456)], radius=S(c, 8), fill=c.theme["bar"])
        c.text((X(324), Y(418)), "捨てました", 15, WHITE)
        c.button([X(620), Y(412), X(744), Y(448)], "取り消す", c.accent)
    return [c]


reg("dx_ac_recovery_path", "action", "choice", _rc_pair, _rc_truth, _rc_render,
    "画面に残っている手がかりから、優先順に使える復旧の手段を選ぶ")
