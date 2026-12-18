"""画像の問題のひな形: 画面認識（screen）、操作判断（action）、状態変化（state_change）。.venv-h2o（Pillow）で動かす。

描画は screens-v3（scripts/make_screen_pairs.py）の Canvas・配色・書体を共通で使う（本番の評価画像と同じ見た目の系統）。
近似対照ペア: 同じ背景（大きさ・テーマ・書体・位置の揺れ・文言）のまま、判定に効く 1 か所だけを変える。
  例: 処理件数 999/1,000 と 1,000/1,000、ボタンの有効と無効、端の小さな文字の状態、経過 45 秒と「タイムアウト」、
      再試行 2/3 回目と 3/3 回目、操作の後の画面で値が変わった項目。
偏り対策: 色（バーの色・ボタンの塗り・状態の点の色）は正解と独立に選ぶか、意味の色を使わない様式を半分以上まぜる。
  有効でも灰色のボタン（副ボタン）、無効でも灰色でないボタン（薄い色・枠だけ）を入れる。choice の選択肢の順は
  画面上の位置と独立に並べ替える（synth_core が正解位置を回す）。
"""
from __future__ import annotations

import math
import os
import random
import sys

from .synth_core import ROOT, Template, register

sys.path.insert(0, ROOT)
from scripts import make_screen_pairs as base  # noqa: E402

THEMES, ACCENTS = base.THEMES, base.ACCENTS
RED, GREEN, GREY, AMBER, WHITE = base.RED, base.GREEN, base.GREY, base.AMBER, base.WHITE
BLUE = (13, 110, 253)
WIDTHS_ONE = list(range(800, 1281, 32))
WIDTHS_TWO = list(range(608, 769, 32))
ASPECTS_TWO = [(16, 10), (4, 3), (3, 2)]
S = base.S


class SynthCanvas(base.Canvas):
    """screens-v3 の Canvas と同じ描き方で、幅・縦横比・小さい文字を指定できるもの。
    乱数を引く回数は引数に左右されない（対照ペアの両側で背景がずれないように）。"""

    def __init__(self, rng, font_files, widths=None, aspects=None, small=None, app=None):
        aw, ah = rng.choice(aspects or base.ASPECTS)
        self.w = rng.choice(widths or WIDTHS_ONE)
        self.h = self.w * ah // aw
        self.theme_name = rng.choice(["light", "light", "warm", "dark"])
        self.theme = THEMES[self.theme_name]
        self.accent = rng.choice(ACCENTS)
        self.font_file = rng.choice(font_files)
        self.s = self.w / 960
        r_small = rng.random() < 0.25
        ts_small, ts_norm = rng.uniform(0.62, 0.74), rng.uniform(0.95, 1.12)
        self.small = r_small if small is None else bool(small)
        self.ts = ts_small if self.small else ts_norm
        self._fonts = {}
        self._ff = os.path.join(base.FONT_DIR, self.font_file)
        self.anonymous = rng.random() < 0.2
        self.app = rng.choice(base.APPS)
        if app is not None:  # state の文と同じアプリ名をタイトルバーに出す（乱数を引く回数は変えない）
            self.app = app
        self.title_name = rng.choice(base.ANON_TITLES) if self.anonymous else self.app
        self.dx = int(rng.randint(-40, 40) * self.s)
        self.dy = int(rng.randint(-15, 30) * self.s)
        self.bar_h = max(28, int(44 * self.s))
        self.rng = rng
        self.texts = []
        self.tags = set()
        from PIL import Image, ImageDraw
        self.img = Image.new("RGB", (self.w, self.h), self.theme["bg"])
        self.d = ImageDraw.Draw(self.img)


def canvas(scene_seed, fonts, two=False, small=None, app=None):
    return SynthCanvas(random.Random(scene_seed), fonts, widths=WIDTHS_TWO if two else None,
                       aspects=ASPECTS_TWO if two else None, small=small, app=app)


def blend(a, b, t):
    return tuple(int(round(x * (1 - t) + y * t)) for x, y in zip(a, b))


def app_state(shared, extra=""):
    return f"{shared['app']}のスクリーンショット。{extra}利用者の指示に沿って、画面の状態を判断する。"


def noul_q(pos, neg=None):
    return {"pos": pos, "neg": neg}


def pick_app(r):
    return r.choice(base.APPS)


def clock_pair(r):
    """操作の前と後の表示時刻（後の方が 1〜20 分遅い）。"""
    h, m = r.randint(8, 20), r.randint(0, 59)
    m2 = m + r.randint(1, 20)
    return {"t0": f"{h}:{m:02d}", "t1": f"{h + m2 // 60}:{m2 % 60:02d}"}


# ================================================================ 画面認識: 処理件数（99/100 と 100/100）
PROG_TASKS = ["データの取り込み", "ファイルのアップロード", "請求書の一括送信", "画像の変換", "顧客データの同期", "バックアップ"]
PROG_STYLES = ("count", "percent", "both")
PROG_TOTALS = [100, 100, 200, 250, 500, 1000, 1200, 2400, 37, 48, 64, 360]


def _prog_pair(ctx, fam):
    task, style = fam
    r = ctx.rng
    total = r.choice(PROG_TOTALS)
    delta = min(r.choice([1, 1, 1, 2, 3]), total - 1)
    shared = {"task": task, "style": style, "total": total, "unit": r.choice(["件", "ファイル", "行"]),
              "file": base.doc_name(r), "thick": r.choice([10, 16, 22]), "start": base.hhmm(r), "app": pick_app(r),
              "bar_color": r.randrange(4), "who": base.person(r)}
    return {"shared": shared, "variants": [{"done": total}, {"done": total - delta}],
            "question": noul_q(f"{task}の処理はすべて終わっているか", f"{task}の処理はまだ終わっていないか"),
            "cues": [{"bar_color": shared["bar_color"]}] * 2, "tags": ["digits", "near_complete"]}


def _prog_truth(f, shared):
    return f["done"] == shared["total"]


def _prog_render(scene_seed, fonts, f, shared):
    c = canvas(scene_seed, fonts, app=shared["app"])
    t = c.theme
    c.chrome("処理状況")
    x0, y0 = c.X(130), c.Y(120)
    x1 = c.w - S(c, 130) + c.dx
    c.panel([x0, y0, x1, y0 + S(c, 250)])
    c.text((x0 + S(c, 36), y0 + S(c, 28)), f"{shared['task']}の進み具合", 21)
    c.text((x0 + S(c, 36), y0 + S(c, 66)), f"対象: {shared['file']}（開始 {shared['start']}、担当 {shared['who']}）", 15, t["sub"])
    th = shared["thick"]
    bx1, bx2, by = x0 + S(c, 36), x1 - S(c, 36), y0 + S(c, 112)
    col = [c.accent, GREEN, BLUE, (108, 117, 125)][shared["bar_color"]]
    c.d.rounded_rectangle([bx1, by, bx2, by + S(c, th)], radius=S(c, th // 2), fill=t["border"])
    frac = f["done"] / shared["total"]
    c.d.rounded_rectangle([bx1, by, bx1 + max(S(c, th), int((bx2 - bx1) * frac)), by + S(c, th)], radius=S(c, th // 2),
                          fill=col)
    pct = math.floor(f["done"] * 100 / shared["total"])
    yy = by + S(c, th + 22)
    if shared["style"] in ("count", "both"):
        c.text((bx1, yy), f"{f['done']:,} / {shared['total']:,} {shared['unit']}", 17)
    if shared["style"] in ("percent", "both"):
        s = f"{pct}%"
        c.text((bx2 - c.text_w(s, 17), yy), s, 17)
    c.tags.add("digits")
    return [c]


register(Template("sc_progress_count", "screen", "image", "noul", [(a, b) for a in PROG_TASKS for b in PROG_STYLES],
                  _prog_pair, _prog_truth, _prog_render, state=lambda sh: app_state(sh, "処理の進み具合を表示している。")))


# ================================================================ 画面認識: ボタンの有効・無効
BTN_FORMS = [("経費の精算", "申請する"), ("休暇の申請", "送信"), ("備品の注文", "注文を確定"), ("会議室の予約", "予約する"),
             ("顧客の登録", "登録"), ("請求書の発行", "発行する")]
DIS_STYLES = ("grey", "faded", "outline")
EN_STYLES = ("accent", "dark_grey", "outline_strong")
FIELD_POOL = [("件名", lambda r: r.choice(["定例の備品", "出張の交通費", "来客対応", "年度末の購入"])),
              ("金額（円）", lambda r: f"{r.randint(1, 250) * 100:,}"), ("日付", lambda r: base.ymd(r)),
              ("申請者", lambda r: base.person(r)), ("部署", lambda r: r.choice(base.DEPTS)),
              ("承認者", lambda r: base.person(r))]
HINTS = ["承認者の確認が終わるまで送信できません", "締め切りを過ぎたため受け付けていません", "前の申請の処理中です"]
DECOYS = ["※ 金額は税込みで入力してください", "※ 下書きは自動で保存されます", "※ 添付は 10MB までです"]


def _btn_pair(ctx, fam):
    form, dis = fam
    r = ctx.rng
    title, btn = form, dict(BTN_FORMS)[form]
    idx = r.sample(range(len(FIELD_POOL)), 3)
    shared = {"form": title, "btn": btn, "dis": dis, "en": r.choice(EN_STYLES), "fields": [FIELD_POOL[i][0] for i in idx],
              "values": [FIELD_POOL[i][1](r) for i in idx], "align": r.choice(["left", "right"]),
              "hint": ctx.pick("hint", ["none", "message"]), "hint_text": r.choice(HINTS), "decoy": r.choice(DECOYS + [""]),
              "app": pick_app(r)}
    grey_en = shared["en"] == "dark_grey"
    grey_dis = dis == "grey"
    return {"shared": shared, "variants": [{"enabled": True}, {"enabled": False}],
            "question": noul_q(f"今、「{btn}」ボタンを押せる状態か", f"今、「{btn}」ボタンは押せない（無効の）状態か"),
            "cues": [{"button_grey": grey_en}, {"button_grey": grey_dis}], "tags": ["enabled_disabled"]}


def _btn_truth(f, shared):
    return f["enabled"]


def draw_button(c, box, label, state):
    t = c.theme
    if state == "accent":
        c.button(box, label, c.accent)
    elif state == "dark_grey":
        c.button(box, label, (108, 117, 125))
    elif state == "outline_strong":
        c.button(box, label, t["panel"], fg=c.accent, outline=c.accent)
    elif state == "grey":
        c.button(box, label, blend(t["panel"], GREY, 0.55), fg=blend(t["panel"], t["text"], 0.35))
    elif state == "faded":
        c.button(box, label, blend(t["panel"], c.accent, 0.3), fg=blend(t["panel"], WHITE, 0.5))
    elif state == "outline":
        c.button(box, label, t["panel"], fg=blend(t["panel"], t["text"], 0.3), outline=blend(t["panel"], t["border"], 0.5))
    else:
        raise ValueError(state)


def _btn_render(scene_seed, fonts, f, shared):
    c = canvas(scene_seed, fonts, app=shared["app"])
    t = c.theme
    c.chrome(shared["form"])
    x0 = c.X(120)
    c.panel([x0, c.bar_h + S(c, 30), c.w - S(c, 120) + c.dx, c.h - S(c, 36)])
    c.text((x0 + S(c, 40), c.bar_h + S(c, 50)), shared["form"], 21)
    fw = S(c, 420)
    for k, (lab, val) in enumerate(zip(shared["fields"], shared["values"])):
        c.field(x0 + S(c, 40), c.bar_h + S(c, 92 + 84 * k), fw, lab, val)
    by = c.bar_h + S(c, 92 + 84 * 3 + 8)
    bw = S(c, 150)
    bx = x0 + S(c, 40) if shared["align"] == "left" else x0 + S(c, 40) + fw - bw
    draw_button(c, [bx, by, bx + bw, by + S(c, 44)], shared["btn"], shared["en"] if f["enabled"] else shared["dis"])
    if shared["decoy"]:
        c.text((x0 + S(c, 40), by + S(c, 60)), shared["decoy"], 14, t["sub"])
    if not f["enabled"] and shared["hint"] == "message":
        c.text((x0 + S(c, 40), by + S(c, 84)), shared["hint_text"], 14, RED)
    return [c]


register(Template("sc_button_state", "screen", "image", "noul", [(a, b) for a, _ in BTN_FORMS for b in DIS_STYLES],
                  _btn_pair, _btn_truth, _btn_render, state=lambda sh: app_state(sh, "入力画面を表示している。")))


# ================================================================ 画面認識: 端の小さな文字の状態（choice）
STATUS_SETS = {
    "sync": ("同期", [("synced", "同期済み"), ("pending", "同期待ち"), ("sync_error", "同期エラー")]),
    "save": ("保存", [("saved", "保存済み"), ("unsaved", "未保存の変更あり"), ("saving", "保存中")]),
    "conn": ("接続", [("online", "オンライン"), ("offline", "オフライン"), ("reconnecting", "再接続中")]),
}
STATUS_LOCS = ("footer_left", "footer_right", "header_right")
SEM_COL = {0: GREEN, 1: AMBER, 2: RED}


def _small_pair(ctx, fam):
    loc, ws = fam
    r = ctx.rng
    kind, sts = STATUS_SETS[ws]
    a, b = r.sample(range(3), 2)
    lines = [f"{base.doc_name(r)}　{base.person(r)}　{base.ymd(r)}" for _ in range(r.randint(3, 5))]
    shared = {"loc": loc, "set": ws, "lines": lines, "dot": ctx.pick("dot", ["semantic", "neutral", "none"]),
              "clock": base.hhmm(r), "app": pick_app(r), "head": r.choice(["文書の一覧", "最近使ったファイル", "共有中のファイル"])}
    return {"shared": shared, "variants": [{"status": sts[a][0]}, {"status": sts[b][0]}],
            "question": f"画面の端に小さく表示されている{kind}の状態はどれか", "options": [(k, v) for k, v in sts],
            "cues": [{"dot": shared["dot"]}] * 2, "tags": ["small_text"]}


def _small_truth(f, shared):
    return f["status"]


def _small_render(scene_seed, fonts, f, shared):
    c = canvas(scene_seed, fonts, small=True, app=shared["app"])
    t = c.theme
    c.chrome("")
    x0 = c.X(60)
    c.panel([x0, c.bar_h + S(c, 24), c.w - S(c, 60) + c.dx, c.h - S(c, 56)])
    c.text((x0 + S(c, 30), c.bar_h + S(c, 44)), shared["head"], 20)
    for k, ln in enumerate(shared["lines"]):
        c.text((x0 + S(c, 30), c.bar_h + S(c, 90 + 38 * k)), ln, 16)
    sts = dict(STATUS_SETS[shared["set"]][1])
    idx = [k for k, _ in STATUS_SETS[shared["set"]][1]].index(f["status"])
    label = f"{sts[f['status']]}　{shared['clock']}"
    tw = c.text_w(label, 12)
    if shared["loc"] == "footer_left":
        x, y = S(c, 24), c.h - S(c, 34)
    elif shared["loc"] == "footer_right":
        x, y = c.w - S(c, 24) - tw, c.h - S(c, 34)
    else:
        x, y = c.w - S(c, 24) - tw, c.bar_h + S(c, 4)
    if shared["dot"] != "none":
        col = SEM_COL[idx] if shared["dot"] == "semantic" else t["sub"]
        r_ = max(3, S(c, 5))
        c.d.ellipse([x - 3 * r_, y + r_, x - r_, y + 3 * r_], fill=col)
    c.text((x, y), label, 12, t["sub"])
    return [c]


register(Template("sc_small_status", "screen", "image", "choice", [(a, b) for a in STATUS_LOCS for b in STATUS_SETS],
                  _small_pair, _small_truth, _small_render, state=lambda sh: app_state(sh, "")))


# ================================================================ 画面認識: 表の中の未承認の行（choice）
TABLE_DOMAINS = {"expense": ("経費精算", ["交通費", "会議費", "書籍代", "宿泊費", "消耗品"]),
                 "leave": ("休暇申請", ["有給休暇", "半日休暇", "特別休暇", "代休"]),
                 "order": ("発注", ["コピー用紙", "トナー", "ノートPC", "モニター", "椅子"]),
                 "renew": ("契約の更新", ["保守契約", "清掃委託", "回線契約", "リース契約"])}


def _table_pair(ctx, fam):
    dom, badge, colpos = fam
    r = ctx.rng
    n = r.choice([3, 4])
    b0 = r.randint(1000, 9000)
    ids = [f"No.{b0 + k * r.randint(1, 3)}" for k in range(n)]
    if len(set(ids)) != n:
        ids = [f"No.{b0 + k}" for k in range(n)]
    rows = [{"id": i, "who": base.person(r), "item": r.choice(TABLE_DOMAINS[dom][1]), "date": base.ymd(r)} for i in ids]
    a, b = r.sample(range(n), 2)
    shared = {"dom": dom, "badge": badge, "colpos": colpos, "rows": rows, "app": pick_app(r)}
    return {"shared": shared, "variants": [{"pending": a}, {"pending": b}],
            "question": "まだ承認されていない（未承認の）行はどれか",
            "options": [(rw["id"], f"{rw['who']}の{rw['item']}（{rw['id']}）") for rw in rows],
            "cues": [{"pending_row_pos": a}, {"pending_row_pos": b}], "tags": ["table"]}


def _table_truth(f, shared):
    return shared["rows"][f["pending"]]["id"]


def _table_render(scene_seed, fonts, f, shared):
    c = canvas(scene_seed, fonts, app=shared["app"])
    t = c.theme
    c.chrome(TABLE_DOMAINS[shared["dom"]][0])
    x0, y0 = c.X(70), c.Y(80)
    x1 = c.w - S(c, 70) + c.dx
    rows = shared["rows"]
    c.panel([x0, y0, x1, y0 + S(c, 110 + 52 * len(rows))])
    c.text((x0 + S(c, 26), y0 + S(c, 20)), f"{TABLE_DOMAINS[shared['dom']][0]}の一覧", 20)
    cols = ["番号", "申請者", "内容", "日付", "状態"]
    if shared["colpos"] == "left":
        cols = ["状態"] + cols[:-1]
    cw = (x1 - x0 - S(c, 52)) / len(cols)
    hy = y0 + S(c, 64)
    for k, cn in enumerate(cols):
        c.text((x0 + S(c, 26) + int(k * cw), hy), cn, 15, t["sub"])
    c.d.line([x0 + S(c, 20), hy + S(c, 28), x1 - S(c, 20), hy + S(c, 28)], fill=t["border"], width=2)
    for i, rw in enumerate(rows):
        y = hy + S(c, 40 + 52 * i)
        pending = i == f["pending"]
        vals = {"番号": rw["id"], "申請者": rw["who"], "内容": rw["item"], "日付": rw["date"],
                "状態": "未承認" if pending else "承認済み"}
        for k, cn in enumerate(cols):
            x = x0 + S(c, 26) + int(k * cw)
            if cn == "状態" and shared["badge"] == "badge":
                s = vals[cn]
                tw = c.text_w(s, 14)
                col = AMBER if pending else GREEN
                c.d.rounded_rectangle([x - S(c, 6), y - S(c, 4), x + tw + S(c, 6), y + S(c, 24)], radius=S(c, 6), fill=col)
                c.text((x, y), s, 14, (33, 37, 41) if pending else WHITE)
            else:
                c.text((x, y), vals[cn], 15)
    return [c]


register(Template("sc_table_status", "screen", "image", "choice",
                  [(d, b, p) for d in TABLE_DOMAINS for b in ("badge", "plain") for p in ("right", "left")],
                  _table_pair, _table_truth, _table_render, state=lambda sh: app_state(sh, "申請の一覧を表示している。")))


# ================================================================ 操作判断: 待機・再試行・成功・中止（choice）
ACT_OPS = [("upload", "アップロード", "{doc} をアップロードして、次の作業に進む"),
           ("mail", "メールの送信", "見積書のメールを送って、次の作業に進む"),
           ("sync", "データの同期", "顧客データを同期して、次の作業に進む"),
           ("pay", "支払いの処理", "請求書の支払いを済ませて、次の作業に進む"),
           ("export", "帳票の出力", "月次の帳票を出力して、次の作業に進む"),
           ("login", "ログイン", "勤怠システムにログインして、打刻を済ませる")]
ACT_LAYOUTS = ("dialog", "inline", "toast")
ACT_OPTIONS = [("wait", "待つ（処理が終わるまで何もしない）"), ("retry", "もう一度実行する（再試行）"),
               ("next", "成功したので次の作業へ進む"), ("escalate", "中止して担当者に知らせる")]
ACT_CONTRASTS = ("wait_retry", "retry_limit", "wait_done", "done_retry", "retry_permission")


def _act_pair(ctx, fam):
    op, layout = fam
    r = ctx.rng
    kind = ctx.pick("contrast", ACT_CONTRASTS)
    T = r.choice([30, 60, 90, 120])
    m = r.choice([3, 3, 5])
    k = r.randint(1, m - 1)
    run_t = {"phase": "running", "elapsed": r.randint(3, T - 2), "timeout": T, "percent": None}
    run_p = {"phase": "running", "elapsed": None, "timeout": None, "percent": r.randint(95, 99)}
    done = {"phase": "done"}
    fail = {"phase": "failed", "error": "network", "attempt": k, "max_attempts": m}
    if kind == "wait_retry":
        va, vb = run_t, {"phase": "failed", "error": "timeout", "attempt": k, "max_attempts": m, "timeout": T}
    elif kind == "retry_limit":
        va, vb = fail, dict(fail, attempt=m)
    elif kind == "wait_done":
        va, vb = run_p, done
    elif kind == "done_retry":
        va, vb = done, fail
    else:
        va, vb = fail, dict(fail, error="permission")
    color = ctx.pick("color", ["semantic", "neutral"])
    shared = {"op": op, "layout": layout, "color": color, "doc": base.doc_name(r), "time": base.hhmm(r),
              "ref": f"{r.randint(100000, 999999)}", "app": pick_app(r)}
    goal = dict((a, g) for a, _b, g in ACT_OPS)[op].format(doc=shared["doc"])
    return {"shared": shared, "variants": [va, vb],
            "question": f"やりたいこと: {goal}。画面を見て、次に取るべき行動はどれか", "options": ACT_OPTIONS,
            "cues": [{"color": color}] * 2, "tags": ["action", kind]}


def _act_truth(f, shared):
    if f["phase"] == "done":
        return "next"
    if f["phase"] == "running":
        return "wait"
    if f.get("error") == "permission" or f["attempt"] >= f["max_attempts"]:
        return "escalate"
    return "retry"


def _act_lines(f, shared):
    name = dict((a, b) for a, b, _g in ACT_OPS)[shared["op"]]
    if f["phase"] == "running":
        title = f"{name}中…"
        detail = (f"経過 {f['elapsed']} 秒（{f['timeout']} 秒でタイムアウト）" if f.get("elapsed") is not None
                  else f"{f['percent']}% 完了")
        meta = "しばらくお待ちください"
    elif f["phase"] == "done":
        title = f"{name}が完了しました"
        detail = f"受付番号 {shared['ref']}（{shared['time']}）"
        meta = "この画面は閉じてかまいません"
    else:
        title = f"{name}に失敗しました"
        detail = {"timeout": f"タイムアウトしました（{f.get('timeout')} 秒）", "network": "サーバーに接続できませんでした",
                  "permission": "この操作を行う権限がありません"}[f["error"]]
        meta = f"再試行 {f['attempt']}/{f['max_attempts']} 回目" + ("（上限に達しました）" if f["attempt"] >= f["max_attempts"] else "")
    return title, detail, meta


def _act_icon_color(c, f, shared):
    if shared["color"] == "neutral":
        return c.accent
    return {"running": BLUE, "done": GREEN, "failed": RED}[f["phase"]]


def _act_render(scene_seed, fonts, f, shared):
    c = canvas(scene_seed, fonts, app=shared["app"])
    t = c.theme
    c.chrome(dict((a, b) for a, b, _g in ACT_OPS)[shared["op"]])
    title, detail, meta = _act_lines(f, shared)
    col = _act_icon_color(c, f, shared)
    lay = shared["layout"]
    if lay == "dialog":
        x0, y0, x1 = c.X(180), c.Y(140), c.w - S(c, 180) + c.dx
        c.panel([x0, y0, x1, y0 + S(c, 230)])
        ix, iy = x0 + S(c, 30), y0 + S(c, 36)
    elif lay == "toast":
        c.panel([S(c, 40), c.bar_h + S(c, 200), c.w - S(c, 40), c.h - S(c, 30)])
        c.text((S(c, 70), c.bar_h + S(c, 220)), f"作業の一覧（{shared['doc']}）", 17)
        x1 = c.w - S(c, 40)
        x0 = max(S(c, 40), x1 - S(c, 600))
        y0 = c.bar_h + S(c, 24)
        c.panel([x0, y0, x1, y0 + S(c, 160)], radius=14)
        ix, iy = x0 + S(c, 22), y0 + S(c, 26)
    else:
        x0, y0 = c.X(90), c.Y(90)
        x1 = c.w - S(c, 90) + c.dx
        c.panel([x0, y0, x1, c.h - S(c, 40)])
        c.text((x0 + S(c, 30), y0 + S(c, 24)), f"{shared['doc']} の処理", 20)
        ix, iy = x0 + S(c, 40), y0 + S(c, 80)
    sz = S(c, 46)
    if f["phase"] == "running":
        c.d.arc([ix, iy, ix + sz, iy + sz], start=30, end=300, fill=col, width=max(3, S(c, 6)))
    else:
        c.d.ellipse([ix, iy, ix + sz, iy + sz], fill=col)
    tx = ix + sz + S(c, 22)
    c.text((tx, iy), title, 22)
    c.text((tx, iy + S(c, 40)), detail, 16, t["sub"])
    c.text((tx, iy + S(c, 70)), meta, 15, t["sub"])
    by = iy + S(c, 108)
    labels = {"running": ["キャンセル"], "done": ["閉じる"], "failed": ["閉じる", "詳細"]}[f["phase"]]
    for j, lb in enumerate(labels):
        bx = tx + j * S(c, 120)
        c.button([bx, by, bx + S(c, 104), by + S(c, 38)], lb, t["panel"], fg=t["text"], outline=t["border"])
    return [c]


register(Template("ac_status_action", "action", "image", "choice", [(a, b) for a, _b, _g in ACT_OPS for b in ACT_LAYOUTS],
                  _act_pair, _act_truth, _act_render, state=lambda sh: app_state(sh, "操作の結果か途中の状態が表示されている。")))


# ================================================================ 操作判断: もう一度押してよいか（二重送信）
RS_FORMS = [("order", "注文", "注文を確定"), ("transfer", "振込", "振込を実行"), ("apply", "申請", "申請する"),
            ("reserve", "予約", "予約する"), ("contact", "問い合わせ", "送信"), ("register", "会員登録", "登録する")]


def _rs_pair(ctx, fam):
    form, layout = fam
    r = ctx.rng
    kind = ctx.pick("contrast", ["sending_failed", "done_failed"])
    other = "sending" if kind == "sending_failed" else "done"
    name, btn = dict((a, (b, c_)) for a, b, c_ in RS_FORMS)[form]
    shared = {"form": form, "layout": layout, "name": name, "btn": btn, "ref": f"{r.randint(10000, 99999)}",
              "amount": f"{r.randint(3, 900) * 100:,}円", "who": base.person(r), "app": pick_app(r)}
    return {"shared": shared, "variants": [{"phase": other}, {"phase": "failed"}],
            "question": noul_q(f"今、「{btn}」ボタンをもう一度押してよいか", f"今は「{btn}」ボタンをもう一度押さずにおくべきか"),
            "tags": ["action", "double_submit"]}


def _rs_truth(f, shared):
    return f["phase"] == "failed"


def _rs_render(scene_seed, fonts, f, shared):
    c = canvas(scene_seed, fonts, app=shared["app"])
    t = c.theme
    c.chrome(shared["name"])
    x0, y0 = c.X(130), c.Y(80)
    x1 = c.w - S(c, 130) + c.dx
    c.panel([x0, y0, x1, c.h - S(c, 40)])
    c.text((x0 + S(c, 36), y0 + S(c, 24)), f"{shared['name']}の内容の確認", 21)
    c.text((x0 + S(c, 36), y0 + S(c, 66)), f"名義: {shared['who']}　金額: {shared['amount']}", 16)
    msg = {"sending": ("送信中です。画面を閉じたり、ボタンをもう一度押したりしないでください。", BLUE),
           "done": (f"{shared['name']}を受け付けました（受付番号 {shared['ref']}）。", GREEN),
           "failed": ("送信できませんでした（通信エラー）。もう一度送信してください。", RED)}[f["phase"]]
    by = y0 + S(c, 110)
    if shared["layout"] == "banner":
        c.d.rectangle([x0 + S(c, 30), by, x1 - S(c, 30), by + S(c, 50)], outline=msg[1], width=3)
        c.text((x0 + S(c, 46), by + S(c, 14)), msg[0], 15)
    else:
        c.text((x0 + S(c, 36), by + S(c, 10)), msg[0], 15, msg[1])
    bx, byy = x0 + S(c, 36), by + S(c, 80)
    c.button([bx, byy, bx + S(c, 170), byy + S(c, 44)], shared["btn"], c.accent)
    return [c]


register(Template("ac_resubmit_ok", "action", "image", "noul", [(a, b) for a, _b, _c in RS_FORMS for b in ("banner", "text")],
                  _rs_pair, _rs_truth, _rs_render, state=lambda sh: app_state(sh, "送信ボタンを押した直後の画面。")))


# ================================================================ 状態変化: 値が変わった項目（2 枚、choice）
REC_KINDS = {
    "customer": ("顧客の情報", [("担当者", "name"), ("電話番号", "phone"), ("状態", "status")]),
    "order": ("注文の詳細", [("数量", "count"), ("金額", "yen"), ("納品日", "date")]),
    "staff": ("社員の情報", [("部署", "dept"), ("内線", "ext"), ("勤務地", "place")]),
    "case": ("案件の詳細", [("進み具合", "status"), ("見積額", "yen"), ("期限", "date")]),
    "stock": ("在庫の状況", [("在庫数", "count"), ("保管場所", "place"), ("最終入荷日", "date")]),
    "reserve": ("予約の内容", [("人数", "count"), ("部屋", "room"), ("開始時刻", "time")]),
}
STATUS_WORDS = ["未対応", "対応中", "完了", "保留"]
PLACES = ["東京本社", "大阪支店", "名古屋倉庫", "横浜倉庫", "福岡支店"]
ROOMS = ["会議室A", "会議室B", "会議室C", "応接室1", "応接室2"]


def _val(kind, r):
    return {"name": lambda: base.person(r), "phone": lambda: f"03-{r.randint(1000, 9999)}-{r.randint(1000, 9999)}",
            "status": lambda: r.choice(STATUS_WORDS), "count": lambda: str(r.randint(2, 480)),
            "yen": lambda: f"{r.randint(10, 999) * 100:,}円", "date": lambda: base.ymd(r), "dept": lambda: r.choice(base.DEPTS),
            "ext": lambda: str(r.randint(1000, 9999)), "place": lambda: r.choice(PLACES), "room": lambda: r.choice(ROOMS),
            "time": lambda: base.hhmm(r)}[kind]()


def _alt(kind, v, r):
    """v と似ているが違う値（1 文字・1 桁だけ違うことが多い）。"""
    for _ in range(50):
        if kind in ("count", "ext"):
            x = str(int(v) + r.choice([-1, 1, 10, -10]))
        elif kind == "yen":
            n = int(v.replace(",", "").replace("円", ""))
            x = f"{n + r.choice([-100, 100, 400, -400]):,}円"
        elif kind == "date":
            y, m, d = v.split("/")
            x = f"{y}/{m}/{max(1, min(28, int(d) + r.choice([-1, 1])) ):02d}"
        elif kind == "phone":
            x = v[:-1] + str((int(v[-1]) + r.randint(1, 9)) % 10)
        elif kind == "time":
            h, mm = v.split(":")
            x = f"{h}:{(int(mm) + r.choice([5, 10, 30])) % 60:02d}"
        else:
            x = _val(kind, r)
        if x != v and not x.startswith("-"):
            return x
    raise RuntimeError("違う値を作れない")


def _fc_pair(ctx, fam):
    rk, layout = fam
    r = ctx.rng
    title, fields = REC_KINDS[rk]
    before = [_val(k, r) for _lab, k in fields]
    alts = [_alt(k, v, r) for (_lab, k), v in zip(fields, before)]
    kind = ctx.pick("contrast", ["field_field", "field_none"])
    a = r.randrange(3)
    b = r.choice([x for x in range(3) if x != a]) if kind == "field_field" else None

    def after(i):
        return [alts[j] if j == i else before[j] for j in range(3)]

    shared = {"rec": rk, "layout": layout, "labels": [lab for lab, _k in fields], "before": before,
              "rid": f"{r.randint(1000, 9999)}", "app": pick_app(r), **clock_pair(r)}
    opts = [(lab, f"「{lab}」の値") for lab, _k in fields] + [("変化なし", "どの項目の値も変わっていない")]
    return {"shared": shared, "variants": [{"after": after(a)}, {"after": after(b) if b is not None else list(before)}],
            "question": "1枚目（操作の前）と2枚目（操作の後）を比べて、値が変わった項目はどれか（表示時刻は除く）",
            "options": opts, "tags": ["state_change", kind]}


def _fc_truth(f, shared):
    diff = [lab for lab, x, y in zip(shared["labels"], shared["before"], f["after"]) if x != y]
    if len(diff) > 1:
        raise ValueError("変わった項目が 2 つ以上")
    return diff[0] if diff else "変化なし"


def _record(c, shared, values, clock):
    t = c.theme
    title = REC_KINDS[shared["rec"]][0]
    c.chrome("")
    x0, y0 = c.X(50), c.Y(60)
    x1 = c.w - S(c, 50) + c.dx
    c.panel([x0, y0, x1, y0 + S(c, 330)])
    c.text((x0 + S(c, 24), y0 + S(c, 18)), f"{title}（No.{shared['rid']}）", 20)
    for k, (lab, v) in enumerate(zip(shared["labels"], values)):
        y = y0 + S(c, 76 + 66 * k)
        if shared["layout"] == "card":
            c.text((x0 + S(c, 30), y), lab, 15, t["sub"])
            c.text((x0 + S(c, 30), y + S(c, 24)), v, 19)
        else:
            c.text((x0 + S(c, 30), y + S(c, 10)), lab, 17, t["sub"])
            c.text((x0 + S(c, 260), y + S(c, 10)), v, 19)
            c.d.line([x0 + S(c, 24), y + S(c, 50), x1 - S(c, 24), y + S(c, 50)], fill=t["border"], width=1)
    c.text((x0 + S(c, 24), y0 + S(c, 296)), f"表示時刻 {clock}", 13, t["sub"])


def _fc_render(scene_seed, fonts, f, shared):
    c0 = canvas(scene_seed, fonts, two=True, app=shared["app"])
    _record(c0, shared, shared["before"], shared["t0"])
    c1 = canvas(scene_seed, fonts, two=True, app=shared["app"])
    _record(c1, shared, f["after"], shared["t1"])
    return [c0, c1]


register(Template("st_field_changed", "state_change", "image", "choice", [(a, b) for a in REC_KINDS for b in ("card", "table")],
                  _fc_pair, _fc_truth, _fc_render,
                  state=lambda sh: f"{sh['app']}のスクリーンショット2枚。1枚目は操作の前、2枚目は操作の後。画面の内容だけから判断する。"))


# ================================================================ 状態変化: 保存の後に保存済みになったか（2 枚）
SAVE_APPS = [("doc", "文書の編集"), ("sheet", "表の編集"), ("settings", "設定の変更"), ("memo", "顧客メモ"),
             ("minutes", "議事録の編集"), ("form", "申請書の作成")]


def _sv_pair(ctx, fam):
    app, loc = fam
    r = ctx.rng
    other = ctx.pick("contrast", ["unsaved", "saving", "error"])
    lines = [f"{base.doc_name(r, ext=False)} について {base.person(r)} さんと確認" for _ in range(r.randint(3, 5))]
    shared = {"kind": app, "loc": loc, "lines": lines, "app": pick_app(r), "title": base.doc_name(r), **clock_pair(r)}
    return {"shared": shared, "variants": [{"after": "saved"}, {"after": other}],
            "question": noul_q("2枚目（保存の操作の後）の時点で、変更は保存された状態か",
                               "2枚目の時点で、まだ保存されていない変更が残っているか"),
            "tags": ["state_change", "save"]}


def _sv_truth(f, shared):
    return f["after"] == "saved"


def _editor(c, shared, status, clock):
    t = c.theme
    c.chrome(dict(SAVE_APPS)[shared["kind"]])
    x0, y0 = c.X(40), c.Y(40)
    x1 = c.w - S(c, 40) + c.dx
    c.panel([x0, c.bar_h + S(c, 50), x1, c.h - S(c, 50)])
    c.text((x0 + S(c, 20), c.bar_h + S(c, 64)), shared["title"], 18)
    for k, ln in enumerate(shared["lines"]):
        c.text((x0 + S(c, 20), c.bar_h + S(c, 104 + 34 * k)), ln, 15)
    lab, col = {"unsaved": ("● 未保存の変更があります", AMBER), "saved": (f"保存済み（{clock}）", t["sub"]),
                "saving": ("保存中…", t["sub"]), "error": ("● 未保存の変更があります", AMBER)}[status]
    y = c.bar_h + S(c, 14) if shared["loc"] == "header" else c.h - S(c, 38)
    c.text((x0 + S(c, 20), y), lab, 14, col)
    if status == "error":
        msg = "保存できませんでした（通信エラー）"
        tw = c.text_w(msg, 14)
        bx = x1 - tw - S(c, 40)
        by = c.h - S(c, 120)
        c.d.rounded_rectangle([bx - S(c, 14), by - S(c, 10), x1 - S(c, 20), by + S(c, 30)], radius=S(c, 8), fill=RED)
        c.text((bx, by), msg, 14, WHITE)


def _sv_render(scene_seed, fonts, f, shared):
    c0 = canvas(scene_seed, fonts, two=True, app=shared["app"])
    _editor(c0, shared, "unsaved", shared["t0"])
    c1 = canvas(scene_seed, fonts, two=True, app=shared["app"])
    _editor(c1, shared, f["after"], shared["t1"])
    return [c0, c1]


register(Template("st_saved", "state_change", "image", "noul", [(a, b) for a, _ in SAVE_APPS for b in ("header", "footer")],
                  _sv_pair, _sv_truth, _sv_render,
                  state=lambda sh: f"{sh['app']}のスクリーンショット2枚。1枚目は編集の途中、2枚目は保存の操作をした後。画面の内容だけから判断する。"))


# ================================================================ 状態変化: 設定をオンにして保存した後（2 枚）
TOG_NAMES = ["メール通知", "プッシュ通知", "二段階認証", "自動バックアップ", "位置情報の利用", "週次レポートの送信", "自動ログアウト",
             "共有リンクの有効期限"]


def _tg_pair(ctx, fam):
    name, style = fam
    r = ctx.rng
    others = r.sample([n for n in TOG_NAMES if n != name], 2)
    pos = r.randrange(3)
    shared = {"name": name, "style": style, "others": others, "other_on": [r.random() < 0.5 for _ in others], "pos": pos,
              "err": ctx.pick("contrast", ["silent", "error"]), "app": pick_app(r)}
    return {"shared": shared, "variants": [{"after_on": True}, {"after_on": False}],
            "question": noul_q(f"2枚目の時点で、「{name}」はオンになっているか", f"2枚目の時点で、「{name}」はオフのままか"),
            "tags": ["state_change", "toggle"]}


def _tg_truth(f, shared):
    return f["after_on"]


def _settings(c, shared, target_on, show_err):
    t = c.theme
    c.chrome("設定")
    x0, y0 = c.X(60), c.Y(70)
    x1 = c.w - S(c, 60) + c.dx
    c.panel([x0, y0, x1, y0 + S(c, 330)])
    names = list(shared["others"])
    names.insert(shared["pos"], shared["name"])
    states = list(shared["other_on"])
    states.insert(shared["pos"], target_on)
    for k, (nm, on) in enumerate(zip(names, states)):
        y = y0 + S(c, 30 + 74 * k)
        c.text((x0 + S(c, 30), y), nm, 18)
        x = x1 - S(c, 110)
        if shared["style"] == "switch":
            c.d.rounded_rectangle([x, y, x + S(c, 60), y + S(c, 32)], radius=S(c, 16), fill=GREEN if on else GREY)
            kx = x + S(c, 30) if on else x + S(c, 2)
            c.d.ellipse([kx, y + S(c, 2), kx + S(c, 28), y + S(c, 30)], fill=WHITE)
        else:
            sz = S(c, 26)
            c.d.rectangle([x, y, x + sz, y + sz], outline=t["text"], width=2, fill=c.accent if on else t["panel"])
            if on:
                c.d.line([x + S(c, 5), y + S(c, 13), x + S(c, 11), y + S(c, 20), x + S(c, 21), y + S(c, 6)], fill=WHITE,
                         width=max(2, S(c, 3)))
            c.text((x + sz + S(c, 10), y + S(c, 2)), "オン" if on else "オフ", 14, t["sub"])
    c.button([x0 + S(c, 30), y0 + S(c, 260), x0 + S(c, 150), y0 + S(c, 300)], "保存", c.accent)
    if show_err:
        c.text((x0 + S(c, 170), y0 + S(c, 270)), "保存できませんでした。もう一度お試しください。", 14, RED)


def _tg_render(scene_seed, fonts, f, shared):
    c0 = canvas(scene_seed, fonts, two=True, app=shared["app"])
    _settings(c0, shared, False, False)
    c1 = canvas(scene_seed, fonts, two=True, app=shared["app"])
    _settings(c1, shared, f["after_on"], (not f["after_on"]) and shared["err"] == "error")
    return [c0, c1]


register(Template("st_toggle_applied", "state_change", "image", "noul", [(a, b) for a in TOG_NAMES for b in ("switch", "checkbox")],
                  _tg_pair, _tg_truth, _tg_render,
                  state=lambda sh: (f"{sh['app']}の設定画面のスクリーンショット2枚。1枚目は操作の前、2枚目は「{sh['name']}」を"
                                    "オンにして保存を押した後。画面の内容だけから判断する。")))
