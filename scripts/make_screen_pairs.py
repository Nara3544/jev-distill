"""画像（スクリーンショット風）＋日本語の判断問題を、対照ペアで作る（v3）。ダウンロードなし。.venv-h2o（Pillow）で動かす。

対照ペア: 文字（state と問い）はまったく同じで、画像だけが違い、そのせいで正解が変わる2問。
  文字だけでは当てられないので、モデルが画像を読んでいるかを確かめられる（画像を真っ白にした対照も評価で使う）。

作るもの（正解は作り方から決まる。人手のラベルも外部の教材も使わない）:
  <out>/eval.jsonl, <out>/dev.jsonl, <out>/train.jsonl と <out>/<split>/*.png, <out>/manifest.json
  各行: id, pair_id, template, split, images（ROOT からの相対パス）, state, q（shim の問い）, type, gold（shim の順）,
        family（ペアの族の代表）, family_keys, content_keys（ハッシュだけ）, eval_tags

v3 で直したこと（PR #5 の独立レビュー）:
  1. 評価先に固定: eval → dev → train の順に、それぞれ別の乱数で作る。eval は train / dev の組数に左右されない
     （--train-pairs を変えても eval と dev はバイト単位で同じ）。dev は eval だけに、train は eval と dev に依存する。
  2. タイトルバーを除いた画面内容の族:
       content_keys … タイトルバーより下の RGB 画素のハッシュと、タイトルバー以外に描いた文字列（順序つき）のハッシュ。
                      全分割を通して一意（同じ分割の中でも重複させない）。
       family_keys  … タイトルバー以外の文字列で、数字を 0 にそろえたもの（数字・タイトルバー・テーマ・大きさ・書体・
                      位置の揺れだけが違う画面は同じ族）。族は eval / dev / train の間で共有させない。
  3. 固定ひな形の種類不足を、表示内容（文言・項目・名前・金額・日付の語彙）とレイアウト（配置・並び・部品の様式・
     画面の大きさと縦横比・文字の大きさ・色）の多様化で補う。ひな形も 2 つ足した（金額と予算の比較、選択中のラジオ）。
  4. 出力先: 既存の中身があるフォルダには書かない（新旧の混在を防ぐ）。全部を隣の作業フォルダで作ってから
     フォルダごと差し替える。--replace のときだけ、古いフォルダを <out>.old-<時刻> に退避して差し替える（消さない）。

未見の条件（eval だけ）: train / dev に無いひな形（toggle, banner）と、train / dev で使わない書体（ヒラギノ丸ゴ、eval の半分）。
eval_tags: small_text（本文の文字が小さい）, digits（数字を読む）, similar_buttons（同じ見た目のボタン）,
           position_swap（ボタンの並び替えで位置が答え）, anonymous_ui（タイトルバーにアプリ名がない）。

注意: 書体は macOS 同梱のヒラギノを使う。作った画像は社内の評価・学習用で、外へ配らない。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import time

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERSION = "screens-v3"
FONT_DIR = "/System/Library/Fonts"
FONTS_TRAIN = ["ヒラギノ角ゴシック W3.ttc", "ヒラギノ角ゴシック W6.ttc"]
FONTS_HELDOUT = ["ヒラギノ丸ゴ ProN W4.ttc"]
ASPECTS = [(16, 10), (4, 3), (16, 9), (3, 2)]
WIDTHS = list(range(800, 1441, 32))
APPS = ["社内の経費精算アプリ", "顧客管理システム", "勤怠管理の画面", "社内ポータル", "請求書の発行ツール", "ファイル共有サービス",
        "在庫管理システム", "契約管理ツール", "採用管理システム", "備品の予約システム", "会議室の予約画面", "社内ヘルプデスク"]
ANON_TITLES = ["", "ウィンドウ", "無題", "アプリ"]

THEMES = {
    "light": {"bg": (246, 247, 249), "panel": (255, 255, 255), "text": (33, 37, 41), "sub": (108, 117, 125),
              "border": (206, 212, 218), "bar": (52, 58, 64)},
    "warm": {"bg": (250, 246, 240), "panel": (255, 253, 250), "text": (45, 38, 30), "sub": (120, 110, 98),
             "border": (215, 205, 190), "bar": (90, 70, 50)},
    "dark": {"bg": (30, 32, 36), "panel": (45, 48, 54), "text": (236, 238, 240), "sub": (160, 166, 172),
             "border": (85, 90, 98), "bar": (20, 22, 25)},
}
ACCENTS = [(13, 110, 253), (0, 102, 204), (79, 70, 229), (14, 116, 144)]
RED, GREEN, GREY, AMBER = (220, 53, 69), (25, 135, 84), (173, 181, 189), (255, 193, 7)
WHITE = (255, 255, 255)

SURNAMES = ["佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺", "山本", "中村", "小林", "加藤", "吉田", "山田", "松本", "井上",
            "木村", "林", "清水", "山口", "森", "池田"]
GIVEN = ["太郎", "花子", "健", "美咲", "翔", "由美", "大輔", "彩", "誠", "直子", "拓也", "恵", "亮", "千尋", "悠", "智子"]
DEPTS = ["営業部", "経理部", "人事部", "総務部", "開発部", "法務部", "購買部", "広報部", "品質保証部", "情報システム部"]
DOC_KINDS = ["見積書", "請求書", "議事録", "企画書", "報告書", "申請書", "発注書", "契約書", "提案資料", "作業手順書", "月次集計"]
EXTS = [".xlsx", ".docx", ".pdf", ".pptx", ".csv", ".zip"]


def person(rng):
    return f"{rng.choice(SURNAMES)} {rng.choice(GIVEN)}"


def doc_name(rng, ext=True):
    s = f"{rng.choice(DOC_KINDS)}_{rng.randint(2025, 2027)}{rng.randint(1, 12):02d}"
    return s + (rng.choice(EXTS) if ext else "")


def hhmm(rng):
    return f"{rng.randint(8, 21)}:{rng.randint(0, 59):02d}"


def ymd(rng):
    return f"{rng.randint(2025, 2027)}/{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}"


class Canvas:
    """1枚の画面。背景（大きさ・テーマ・書体・文字の大きさ・位置の揺れ）は rng から決まり、ペアの両側で同じ。
    タイトルバー以外に描いた文字列は self.texts に順に残る（族の鍵に使う）。"""

    def __init__(self, rng, font_files):
        aw, ah = rng.choice(ASPECTS)
        self.w = rng.choice(WIDTHS)
        self.h = self.w * ah // aw
        self.theme_name = rng.choice(["light", "light", "warm", "dark"])
        self.theme = THEMES[self.theme_name]
        self.accent = rng.choice(ACCENTS)
        self.font_file = rng.choice(font_files)
        ff = os.path.join(FONT_DIR, self.font_file)
        self.s = self.w / 960
        self.small = rng.random() < 0.25
        self.ts = rng.uniform(0.72, 0.82) if self.small else rng.uniform(0.95, 1.12)
        self._fonts = {}
        self._ff = ff
        self.anonymous = rng.random() < 0.2
        self.app = rng.choice(APPS)
        self.title_name = rng.choice(ANON_TITLES) if self.anonymous else self.app
        self.dx = int(rng.randint(-50, 50) * self.s)
        self.dy = int(rng.randint(-20, 40) * self.s)
        self.bar_h = max(28, int(44 * self.s))
        self.rng = rng
        self.texts = []
        self.tags = set()
        self.img = Image.new("RGB", (self.w, self.h), self.theme["bg"])
        self.d = ImageDraw.Draw(self.img)

    def f(self, px, chrome=False):
        size = max(10, int(px * self.s * (1.0 if chrome else self.ts)))
        if size not in self._fonts:
            self._fonts[size] = ImageFont.truetype(self._ff, size)
        return self._fonts[size]

    def chrome(self, suffix=""):
        """タイトルバー（族の鍵には入れない）。"""
        t = self.theme
        self.d.rectangle([0, 0, self.w, self.bar_h], fill=t["bar"])
        title = " ― ".join(x for x in (self.title_name, suffix) if x)
        if title:
            self.d.text((int(16 * self.s), int(11 * self.s)), title, font=self.f(18, chrome=True), fill=WHITE)

    def panel(self, box, radius=10):
        t = self.theme
        self.d.rounded_rectangle(box, radius=int(radius * self.s), fill=t["panel"], outline=t["border"], width=2)

    def text(self, xy, s, px=18, color=None):
        self.texts.append(s)
        self.d.text(xy, s, font=self.f(px), fill=color or self.theme["text"])

    def text_w(self, s, px=18):
        bb = self.d.textbbox((0, 0), s, font=self.f(px))
        return bb[2] - bb[0]

    def button(self, box, label, fill, fg=WHITE, outline=None):
        self.texts.append(label)
        self.d.rounded_rectangle(box, radius=int(6 * self.s), fill=fill, outline=outline, width=2 if outline else 0)
        f = self.f(17)
        bb = self.d.textbbox((0, 0), label, font=f)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        self.d.text((cx - (bb[2] - bb[0]) / 2, cy - (bb[3] - bb[1]) / 2 - bb[1]), label, font=f, fill=fg)

    def field(self, x, y, w, label, value, error=None):
        s = self.s
        self.text((x, y), label, 15, self.theme["sub"])
        box = [x, y + int(22 * s), x + w, y + int(58 * s)]
        self.d.rounded_rectangle(box, radius=int(5 * s), fill=self.theme["panel"],
                                 outline=RED if error else self.theme["border"], width=3 if error else 2)
        if value:
            self.text((x + int(10 * s), y + int(30 * s)), value, 16)
        if error:
            self.text((x, y + int(62 * s)), error, 14, RED)

    def X(self, v):
        return int(v * self.s) + self.dx

    def Y(self, v):
        return int(v * self.s) + self.dy


def S(c, v):
    return int(v * c.s)


def noul(v_true):
    return [1.0, 0.0] if v_true else [0.0, 1.0]


def onehot(n, k):
    g = [0.0] * n
    g[k] = 1.0
    return g


# ---------------------------------------------------------------- ひな形（各 variant で正解が変わる）
# 乱数は variant で分岐する前にすべて引く（ペアの両側で背景がずれないように）。
SAVE_OK = ["保存しました", "変更を保存しました", "登録が完了しました", "更新が完了しました", "下書きを保存しました"]
SAVE_NG = ["保存できませんでした", "保存に失敗しました", "更新できませんでした", "登録に失敗しました", "エラーのため保存できません"]
SAVE_OK_D = ["変更内容はすべて反映されています。", "{doc} を最新の状態にしました。", "{n} 件の項目を更新しました。",
             "{time} に保存されました。", "担当の {who} さんにも通知しました。"]
SAVE_NG_D = ["サーバーに接続できません。もう一度お試しください。", "{doc} は {who} さんが編集中です。",
             "入力内容に誤りがあります（{n} 件）。", "通信がタイムアウトしました（{time}）。", "保存先の容量が不足しています。"]
SAVE_Q = ["直前の保存は成功したか", "保存の操作はうまくいったか", "変更は保存されたか"]
CLOSE_LABELS = ["閉じる", "OK", "一覧へ戻る", "続ける"]


def t_save_result(c, v):
    r = c.rng
    p = dict(ok=r.choice(SAVE_OK), ng=r.choice(SAVE_NG), okd=r.choice(SAVE_OK_D), ngd=r.choice(SAVE_NG_D),
             doc=doc_name(r), n=r.randint(2, 48), time=hhmm(r), who=r.choice(SURNAMES), btn=r.choice(CLOSE_LABELS),
             layout=r.choice(["dialog", "toast", "inline"]), icon=r.choice(["circle", "square"]), qi=r.choice(SAVE_Q),
             ref=f"No.{r.randint(10000, 99999)}")
    c.chrome(r.choice(["", "編集", "詳細"]))
    title, detail = (p["ok"], p["okd"]) if v == 0 else (p["ng"], p["ngd"])
    detail = detail.format(doc=p["doc"], n=p["n"], time=p["time"], who=p["who"])
    col = GREEN if v == 0 else RED
    if p["layout"] == "dialog":
        x0, y0, x1 = c.X(200), c.Y(150), c.w - S(c, 200) + c.dx
        c.panel([x0, y0, x1, y0 + S(c, 220)])
        ix, iy = x0 + S(c, 30), y0 + S(c, 40)
        tx = x0 + S(c, 100)
        by = y0 + S(c, 160)
        bx = x1 - S(c, 130)
    elif p["layout"] == "toast":
        x1 = c.w - S(c, 40)
        x0 = max(S(c, 40), x1 - S(c, 560))
        y0 = c.bar_h + S(c, 30)
        c.panel([S(c, 40), y0 + S(c, 170), c.w - S(c, 40), c.h - S(c, 30)])
        c.text((S(c, 70), y0 + S(c, 190)), f"伝票 {p['ref']}", 18)
        c.panel([x0, y0, x1, y0 + S(c, 150)], radius=14)
        ix, iy = x0 + S(c, 20), y0 + S(c, 30)
        tx = x0 + S(c, 85)
        by = y0 + S(c, 98)
        bx = x1 - S(c, 120)
    else:
        x0, y0 = c.X(100), c.Y(90)
        c.panel([x0, y0, c.w - S(c, 100) + c.dx, c.h - S(c, 40)])
        c.text((x0 + S(c, 30), y0 + S(c, 25)), f"伝票 {p['ref']} の編集", 20)
        c.d.rectangle([x0 + S(c, 30), y0 + S(c, 70), c.w - S(c, 130) + c.dx, y0 + S(c, 190)], outline=col, width=3)
        ix, iy = x0 + S(c, 50), y0 + S(c, 95)
        tx = x0 + S(c, 115)
        by = y0 + S(c, 220)
        bx = x0 + S(c, 30)
    if p["icon"] == "circle":
        c.d.ellipse([ix, iy, ix + S(c, 50), iy + S(c, 50)], fill=col)
    else:
        c.d.rounded_rectangle([ix, iy, ix + S(c, 50), iy + S(c, 50)], radius=S(c, 8), fill=col)
    c.text((tx, iy + S(c, 4)), title, 24, None if v == 0 else RED)
    c.text((tx, iy + S(c, 48)), detail, 15, c.theme["sub"])
    c.button([bx, by, bx + S(c, 100), by + S(c, 40)], p["btn"], c.accent)
    q = {"type": "noul", "instructions": f"画面を見て答える: {p['qi']}",
         "criteria": {"true": "保存は成功した", "false": "保存は失敗した"}}
    return q, noul(v == 0)


FORM_TITLES = ["出張旅費の精算", "備品の購入申請", "休暇の申請", "交通費の精算", "会議室の予約", "研修の申込み", "在宅勤務の申請",
               "名刺の発注", "システム利用の申請"]
FORM_FIELDS = [("件名", lambda r, t: t), ("金額（円）", lambda r, t: f"{r.randint(1, 250) * 100:,}"),
               ("日付", lambda r, t: ymd(r)), ("申請者", lambda r, t: person(r)), ("部署", lambda r, t: r.choice(DEPTS)),
               ("承認者", lambda r, t: person(r)), ("備考", lambda r, t: r.choice(["特になし", "至急", "前回と同じ", "見積添付"]))]
SEND_LABELS = ["送信", "申請する", "確定", "提出"]
DISABLED_MSG = ["必須項目が未入力です", "未入力の項目があります", "{label}を入力してください", None]


def t_send_enabled(c, v):
    r = c.rng
    title = r.choice(FORM_TITLES)
    idx = r.sample(range(len(FORM_FIELDS)), 3)
    vals = [FORM_FIELDS[i][1](r, title) for i in idx]
    missing = r.randrange(3)
    btn = r.choice(SEND_LABELS)
    msg = r.choice(DISABLED_MSG)
    align = r.choice(["left", "right"])
    fw = S(c, r.choice([360, 400, 460]))
    c.chrome(title)
    x0 = c.X(120)
    c.panel([x0, c.bar_h + S(c, 30), c.w - S(c, 120) + c.dx, c.h - S(c, 40)])
    c.text((x0 + S(c, 40), c.bar_h + S(c, 50)), title, 21)
    for k, i in enumerate(idx):
        val = "" if (v == 1 and k == missing) else vals[k]
        c.field(x0 + S(c, 40), c.bar_h + S(c, 95 + 88 * k), fw, FORM_FIELDS[i][0], val)
    by = c.bar_h + S(c, 95 + 88 * 3 + 10)
    bw = S(c, 140)
    bx = x0 + S(c, 40) if align == "left" else x0 + S(c, 40) + fw - bw
    if v == 0:
        c.button([bx, by, bx + bw, by + S(c, 44)], btn, c.accent)
    else:
        c.button([bx, by, bx + bw, by + S(c, 44)], btn, GREY, fg=(230, 230, 230))
        if msg:
            m = msg.format(label=FORM_FIELDS[idx[missing]][0])
            mx_ = bx + bw + S(c, 16) if align == "left" else x0 + S(c, 40)
            my_ = by + S(c, 12) if align == "left" else by + S(c, 52)
            c.text((mx_, my_), m, 15, RED)
    q = {"type": "noul", "instructions": f"画面を見て答える: 今、「{btn}」ボタンを押せる状態か",
         "criteria": {"true": "押せる（有効）", "false": "押せない（無効）"}}
    return q, noul(v == 0)


ERR_FIELDS = [("name", "氏名", lambda r: person(r), "氏名を入力してください"),
              ("email", "メールアドレス", lambda r: f"{r.choice(['taro', 'hana', 'k.sato', 'info', 'yamada'])}@example",
               "メールアドレスの形式が正しくありません"),
              ("phone", "電話番号", lambda r: f"0{r.randint(3, 9)}-{r.randint(1000, 9999)}-{r.randint(10, 99)}",
               "電話番号の桁数が足りません"),
              ("zip", "郵便番号", lambda r: f"{r.randint(100, 999)}-{r.randint(10, 99)}", "郵便番号は7桁で入力してください"),
              ("employee_id", "社員番号", lambda r: f"E{r.randint(100, 9999)}", "社員番号が見つかりません"),
              ("dept", "部署", lambda r: r.choice(DEPTS), "部署を選び直してください"),
              ("birthday", "生年月日", lambda r: f"{r.randint(1960, 2004)}/{r.randint(1, 12)}/{r.randint(30, 35)}",
               "日付が正しくありません")]


def t_error_field(c, v, arg):
    r = c.rng
    n, bads = arg
    idx = r.sample(range(len(ERR_FIELDS)), n)
    vals = [ERR_FIELDS[i][2](r) for i in idx]
    cols = r.choice([1, 2]) if n == 4 else 1
    head = r.choice(["新規登録", "プロフィールの編集", "取引先の登録", "社員情報の更新"])
    c.chrome(head)
    x0 = c.X(110)
    c.panel([x0, c.bar_h + S(c, 25), c.w - S(c, 110) + c.dx, c.h - S(c, 30)])
    bad = bads[v]
    fw = S(c, 300 if cols == 2 else 460)
    n_rows = (n + cols - 1) // cols
    pitch = min(115, int((c.h / c.s - 44 - 140) / n_rows))
    for k, i in enumerate(idx):
        col, row = (k % cols, k // cols)
        x = x0 + S(c, 40) + col * (fw + S(c, 50))
        y = c.bar_h + S(c, 50 + pitch * row)
        key, lab, _val, err = ERR_FIELDS[i]
        c.field(x, y, fw, lab, vals[k], err if k == bad else None)
    q = {"type": "choice", "instructions": "画面を見て答える: 入力エラーが出ている欄はどれか",
         "criteria": {ERR_FIELDS[i][0]: ERR_FIELDS[i][1] for i in idx}}
    return q, onehot(n, bad)


CONSENT_LABELS = ["利用規約に同意する", "利用規約とプライバシーポリシーに同意する", "上記の内容を確認し、同意します",
                  "個人情報の取り扱いに同意する", "社内規程を読み、内容に同意する"]
DECOY_LABELS = ["お知らせメールを受け取る", "次回から表示しない", "ログイン状態を保持する", "利用状況の送信を許可する"]
CONSENT_HEAD = ["ご利用の前に", "最初に確認してください", "利用開始の手続き", "アカウントの有効化"]


def t_consent(c, v):
    r = c.rng
    label, decoy, head = r.choice(CONSENT_LABELS), r.choice(DECOY_LABELS), r.choice(CONSENT_HEAD)
    decoy_on, decoy_first = r.random() < 0.5, r.random() < 0.5
    style = r.choice(["filled", "tick"])
    nxt = r.choice(["次へ", "はじめる", "登録する"])
    c.chrome(r.choice(["利用開始", "登録", ""]))
    x0, y0 = c.X(160), c.Y(110)
    c.panel([x0, y0, c.w - S(c, 160) + c.dx, y0 + S(c, 360)])
    c.text((x0 + S(c, 40), y0 + S(c, 30)), head, 22)
    c.text((x0 + S(c, 40), y0 + S(c, 75)), "以下の内容をお読みのうえ、必要な項目にチェックしてください。", 15, c.theme["sub"])

    def box(bx, by, on, lab):
        sz = S(c, 26)
        filled = on and style == "filled"
        c.d.rectangle([bx, by, bx + sz, by + sz], outline=c.theme["text"], width=2,
                      fill=c.accent if filled else c.theme["panel"])
        if on:
            col = WHITE if filled else c.accent
            c.d.line([bx + S(c, 5), by + S(c, 13), bx + S(c, 11), by + S(c, 20), bx + S(c, 21), by + S(c, 6)],
                     fill=col, width=max(2, S(c, 3)))
        c.text((bx + S(c, 40), by + S(c, 2)), lab, 17)

    rows = [(label, v == 0), (decoy, decoy_on)]
    if decoy_first:
        rows.reverse()
    for k, (lab, on) in enumerate(rows):
        box(x0 + S(c, 40), y0 + S(c, 130 + 55 * k), on, lab)
    c.button([x0 + S(c, 40), y0 + S(c, 260), x0 + S(c, 200), y0 + S(c, 304)], nxt, c.accent)
    q = {"type": "noul", "instructions": f"画面を見て答える: 「{label}」のチェックボックスにチェックが入っているか"}
    return q, noul(v == 0)


BUTTON_SETS = [("保存", "保存しない", "キャンセル"), ("上書き保存", "破棄", "戻る"), ("保存して閉じる", "保存せずに閉じる", "キャンセル"),
               ("変更を保存", "変更を破棄", "編集を続ける"), ("保存する", "閉じる（保存しない）", "やめる")]
DIALOG_MSG = ["変更を保存しますか？", "「{doc}」への変更を保存しますか？", "編集中の内容があります", "保存されていない変更があります"]
DIALOG_SUB = ["保存しないと、編集内容は失われます。", "{who} さんと共有中のファイルです。", "最後の保存は {time} です。",
              "このまま閉じると {n} か所の変更が消えます。"]


def t_which_button(c, v, orders):
    r = c.rng
    labels = r.choice(BUTTON_SETS)
    msg = r.choice(DIALOG_MSG).format(doc=doc_name(r))
    sub = r.choice(DIALOG_SUB).format(who=r.choice(SURNAMES), time=hhmm(r), n=r.randint(2, 30))
    similar = r.random() < (0.75 if c.split == "eval" else 0.5)
    align = r.choice(["center", "right", "left"])
    bw = S(c, r.choice([150, 170, 190]))
    c.chrome(r.choice(["", "編集中", "確認"]))
    x0, y0 = c.X(150), c.Y(150)
    x1 = c.w - S(c, 150) + c.dx
    c.panel([x0, y0, x1, y0 + S(c, 240)])
    c.text((x0 + S(c, 30), y0 + S(c, 30)), msg, 23)
    c.text((x0 + S(c, 30), y0 + S(c, 75)), sub, 16, c.theme["sub"])
    order = orders[v]
    gap = S(c, 20)
    total = 3 * bw + 2 * gap
    bx = {"center": (x0 + x1 - total) // 2, "right": x1 - S(c, 30) - total, "left": x0 + S(c, 30)}[align]
    colors = [c.accent, RED, GREY]
    for i, j in enumerate(order):
        box = [bx + i * (bw + gap), y0 + S(c, 160), bx + i * (bw + gap) + bw, y0 + S(c, 204)]
        if similar:
            c.button(box, labels[j], c.theme["panel"], fg=c.theme["text"], outline=c.theme["border"])
        else:
            c.button(box, labels[j], colors[j])
    c.tags.add("position_swap")
    if similar:
        c.tags.add("similar_buttons")
    q = {"type": "choice", "instructions": "やりたいこと: 変更を捨ててウィンドウを閉じる。画面を見て、押すべきボタンの位置を答える",
         "criteria": {"left": "左のボタン", "center": "真ん中のボタン", "right": "右のボタン"}}
    return q, onehot(3, order.index(1))


LEVELS = ["4分の1未満", "4分の1以上、半分未満", "半分以上、4分の3未満", "4分の3以上"]
PROG_MSG = ["{f} をアップロードしています", "{f} を送信中", "{f} を同期しています", "{f} をダウンロードしています",
            "{f} を変換しています"]


def t_progress(c, v, levels):
    r = c.rng
    f = doc_name(r)
    msg = r.choice(PROG_MSG).format(f=f)
    fracs = [r.uniform(0.04 + 0.25 * lv, 0.21 + 0.25 * lv) for lv in range(4)]
    show_pct = r.random() < 0.5
    rest = r.choice([None, "残り約 {m} 分", "{k} 件中"])
    m, k = r.randint(1, 30), r.randint(3, 60)
    thick = r.choice([12, 18, 24])
    c.chrome(r.choice(["転送", "アップロード", ""]))
    x0, y0 = c.X(140), c.Y(150)
    x1 = c.w - S(c, 140) + c.dx
    c.panel([x0, y0, x1, y0 + S(c, 210)])
    lv = levels[v]
    frac = fracs[lv]
    c.text((x0 + S(c, 40), y0 + S(c, 30)), msg, 18)
    bx1, bx2, by = x0 + S(c, 40), x1 - S(c, 40), y0 + S(c, 90)
    c.d.rounded_rectangle([bx1, by, bx2, by + S(c, thick)], radius=S(c, thick // 2), fill=c.theme["border"])
    c.d.rounded_rectangle([bx1, by, bx1 + max(S(c, thick), int((bx2 - bx1) * frac)), by + S(c, thick)],
                          radius=S(c, thick // 2), fill=c.accent)
    if show_pct:
        c.text((bx1, by + S(c, thick + 18)), f"{int(frac * 100)}%", 16, c.theme["sub"])
        c.tags.add("digits")
    if rest:
        c.text((bx2 - S(c, 160), by + S(c, thick + 18)), rest.format(m=m, k=k), 14, c.theme["sub"])
    q = {"type": "score", "instructions": "画面を見て答える: 処理の進み具合（バーの長さ）", "criteria": LEVELS}
    return q, onehot(4, lv)


TAB_SETS = [[("inbox", "受信"), ("notice", "通知"), ("settings", "設定"), ("help", "ヘルプ")],
            [("home", "ホーム"), ("task", "タスク"), ("message", "メッセージ"), ("report", "レポート")],
            [("all", "すべて"), ("mine", "自分の担当"), ("done", "完了"), ("archive", "アーカイブ")],
            [("order", "注文"), ("ship", "出荷"), ("stock", "在庫"), ("invoice", "請求")]]
LIST_ITEMS = ["{doc} の確認依頼", "{who} さんからのコメント", "{date} の会議の議事録", "{doc} の承認待ち", "経費申請 {n} 件"]


def t_badge_tab(c, v, sel):
    r = c.rng
    tabs = r.choice(TAB_SETS)
    style = r.choice(["box", "underline"])
    counts = r.randint(1, 99)
    items = [r.choice(LIST_ITEMS).format(doc=doc_name(r, ext=False), who=r.choice(SURNAMES), date=ymd(r), n=r.randint(2, 9))
             for _ in range(r.randint(2, 4))]
    tw = S(c, r.choice([130, 150, 170]))
    c.chrome(r.choice(["", "ダッシュボード"]))
    x0 = c.X(60)
    ty = c.bar_h + S(c, 26)
    for i, (_k, lab) in enumerate(tabs):
        x = x0 + i * (tw + S(c, 10))
        if style == "box":
            c.d.rounded_rectangle([x, ty, x + tw, ty + S(c, 46)], radius=S(c, 8), fill=c.theme["panel"],
                                  outline=c.theme["border"], width=2)
        else:
            c.d.line([x, ty + S(c, 46), x + tw, ty + S(c, 46)], fill=c.theme["border"], width=max(2, S(c, 3)))
        c.text((x + S(c, 18), ty + S(c, 12)), lab, 17)
        if i == sel[v]:
            c.d.ellipse([x + tw - S(c, 34), ty - S(c, 8), x + tw - S(c, 4), ty + S(c, 22)], fill=RED)
            c.d.text((x + tw - S(c, 28), ty - S(c, 6)), str(counts), font=c.f(13), fill=WHITE)
    c.panel([x0, ty + S(c, 70), c.w - S(c, 60) + c.dx, c.h - S(c, 30)])
    for k, it in enumerate(items):
        c.text((x0 + S(c, 30), ty + S(c, 95 + 40 * k)), it, 16)
    q = {"type": "choice", "instructions": "画面を見て答える: 未読の赤いバッジが付いているタブはどれか",
         "criteria": {k: lab for k, lab in tabs}}
    return q, onehot(4, sel[v])


EXPENSE_ITEMS = ["交通費", "宿泊費", "会議費", "消耗品", "書籍代", "通信費", "接待費", "印刷代", "送料", "研修費"]


def t_amount_check(c, v):
    """合計金額と予算（設問の数字）を比べる。数字を読まないと解けない。"""
    r = c.rng
    budget = r.randint(30, 200) * 1000
    names = r.sample(EXPENSE_ITEMS, r.randint(2, 4))
    under = budget - r.randint(max(1, budget // 100), budget // 7)
    over = budget + r.randint(max(1, budget // 100), budget // 7)
    cuts = sorted(r.sample(range(1, under), len(names) - 1))
    amounts = [b - a for a, b in zip([0] + cuts, cuts + [under])]
    head = r.choice(["今月の経費", "出張の精算", "部署の購入申請", "プロジェクト費用"])
    who = person(r)
    c.chrome(r.choice(["精算", "明細", ""]))
    x0, y0 = c.X(150), c.Y(80)
    x1 = c.w - S(c, 150) + c.dx
    c.panel([x0, y0, x1, y0 + S(c, 120 + 42 * len(names) + 80)])
    c.text((x0 + S(c, 30), y0 + S(c, 25)), f"{head}（申請者: {who}）", 20)
    amts = list(amounts)
    if v == 1:
        amts[-1] += over - under
    for k, (nm, a_) in enumerate(zip(names, amts)):
        y = y0 + S(c, 85 + 42 * k)
        c.text((x0 + S(c, 40), y), nm, 17)
        s = f"{a_:,}円"
        c.text((x1 - S(c, 40) - c.text_w(s, 17), y), s, 17)
    y = y0 + S(c, 85 + 42 * len(names) + 10)
    c.d.line([x0 + S(c, 30), y, x1 - S(c, 30), y], fill=c.theme["border"], width=2)
    tot = f"{sum(amts):,}円"
    c.text((x0 + S(c, 40), y + S(c, 15)), "合計", 19)
    c.text((x1 - S(c, 40) - c.text_w(tot, 19), y + S(c, 15)), tot, 19)
    c.tags.add("digits")
    q = {"type": "noul", "instructions": f"画面を見て答える: 合計金額は予算の {budget:,}円 を超えているか"}
    return q, noul(v == 1)


RADIO_GROUPS = [("支払い方法", [("transfer", "銀行振込"), ("card", "クレジットカード"), ("invoice", "請求書払い"),
                             ("debit", "口座振替"), ("emoney", "電子マネー")]),
                ("配送方法", [("standard", "通常便"), ("express", "お急ぎ便"), ("pickup", "店頭受け取り"), ("mail", "メール便")]),
                ("承認ルート", [("manager", "上長のみ"), ("dept", "部長まで"), ("exec", "役員まで"), ("none", "承認なし")]),
                ("通知の頻度", [("each", "毎回"), ("daily", "1日1回"), ("weekly", "週1回"), ("never", "通知しない")])]


def t_radio_selected(c, v, arg):
    r = c.rng
    n, sels = arg
    group, opts = r.choice(RADIO_GROUPS)
    chosen = r.sample(opts, n)
    layout = r.choice(["vertical", "horizontal"]) if n == 3 else "vertical"
    c.chrome(r.choice(["設定", "注文", ""]))
    x0, y0 = c.X(150), c.Y(100)
    c.panel([x0, y0, c.w - S(c, 150) + c.dx, y0 + S(c, 110 + 50 * n)])
    c.text((x0 + S(c, 30), y0 + S(c, 25)), group, 20)
    for k, (_key, lab) in enumerate(chosen):
        if layout == "vertical":
            x, y = x0 + S(c, 40), y0 + S(c, 80 + 50 * k)
        else:
            x, y = x0 + S(c, 40) + k * S(c, 220), y0 + S(c, 85)
        rr = S(c, 13)
        c.d.ellipse([x, y, x + 2 * rr, y + 2 * rr], outline=c.theme["text"], width=2, fill=c.theme["panel"])
        if k == sels[v]:
            c.d.ellipse([x + S(c, 6), y + S(c, 6), x + 2 * rr - S(c, 6), y + 2 * rr - S(c, 6)], fill=c.accent)
        c.text((x + 2 * rr + S(c, 12), y), lab, 17)
    q = {"type": "choice", "instructions": f"画面を見て答える: 「{group}」で選ばれている項目はどれか",
         "criteria": {k: lab for k, lab in chosen}}
    return q, onehot(n, sels[v])


TOGGLES = ["メール通知", "プッシュ通知", "二段階認証", "自動バックアップ", "ダークモード", "位置情報の利用", "週次レポートの送信",
           "自動ログアウト"]


def t_toggle(c, v):  # eval だけ
    r = c.rng
    names = r.sample(TOGGLES, 3)
    target = r.randrange(3)
    states = [r.random() < 0.5 for _ in range(3)]
    c.chrome(r.choice(["設定", "環境設定", ""]))
    x0, y0 = c.X(140), c.Y(90)
    x1 = c.w - S(c, 140) + c.dx
    c.panel([x0, y0, x1, y0 + S(c, 300)])
    for k, nm in enumerate(names):
        on = (v == 0) if k == target else states[k]
        y = y0 + S(c, 35 + 85 * k)
        c.text((x0 + S(c, 40), y), nm, 19)
        x = x1 - S(c, 120)
        c.d.rounded_rectangle([x, y, x + S(c, 64), y + S(c, 34)], radius=S(c, 17), fill=GREEN if on else GREY)
        kx = x + S(c, 32) if on else x + S(c, 2)
        c.d.ellipse([kx, y + S(c, 2), kx + S(c, 30), y + S(c, 32)], fill=WHITE)
    q = {"type": "noul", "instructions": f"画面を見て答える: 「{names[target]}」の設定はオンになっているか"}
    return q, noul(v == 0)


BANNER_TXT = {"maintenance": (["メンテナンスのお知らせ", "定期メンテナンスの予定", "システム停止のお知らせ"], (13, 110, 253),
                              "{date} {h}:00〜{h2}:00 はご利用いただけません"),
              "payment_failed": (["お支払いに失敗しました", "決済エラー", "請求の引き落としができませんでした"], RED,
                                 "カードの有効期限をご確認ください（{date}）"),
              "none": (None, None, None)}
BANNER_KEYS = ["maintenance", "payment_failed", "none"]


def t_banner(c, v, sel):  # eval だけ
    r = c.rng
    titles = {k: (r.choice(BANNER_TXT[k][0]) if BANNER_TXT[k][0] else None) for k in BANNER_KEYS}
    date, h = ymd(r), r.randint(0, 5)
    widgets = [f"{r.choice(['今月の申請', '未処理の件数', '今週の売上', '在庫の警告'])}: {r.randint(1, 999)}" for _ in range(3)]
    c.chrome(r.choice(["", "ホーム"]))
    k = BANNER_KEYS[sel[v]]
    top = c.bar_h + S(c, 16)
    if titles[k]:
        _t, col, body = BANNER_TXT[k]
        c.d.rectangle([S(c, 40), top, c.w - S(c, 40), top + S(c, 70)], fill=col)
        c.text((S(c, 60), top + S(c, 10)), titles[k], 19, WHITE)
        c.text((S(c, 60), top + S(c, 40)), body.format(date=date, h=h, h2=h + 3), 14, WHITE)
    c.panel([S(c, 40), top + S(c, 90), c.w - S(c, 40), c.h - S(c, 30)])
    c.text((S(c, 70), top + S(c, 120)), "ダッシュボード", 22)
    for j, wtxt in enumerate(widgets):
        c.text((S(c, 70) + j * S(c, 270), top + S(c, 180)), wtxt, 16, c.theme["sub"])
    q = {"type": "choice", "instructions": "画面を見て答える: 画面上部に出ているお知らせの種類",
         "criteria": {"maintenance": "メンテナンスの予告", "payment_failed": "支払いの失敗", "none": "お知らせは出ていない"}}
    return q, onehot(3, sel[v])


def _two(rng, n):
    a, b = rng.sample(range(n), 2)
    return [a, b]


def _two_orders(rng):
    while True:
        o1, o2 = rng.sample(range(3), 3), rng.sample(range(3), 3)
        if o1.index(1) != o2.index(1):
            return [o1, o2]


def _n_two(rng):
    n = rng.choice([3, 4])
    return (n, _two(rng, n))


TEMPLATES = {
    "save_result": (t_save_result, None),
    "send_enabled": (t_send_enabled, None),
    "error_field": (t_error_field, _n_two),
    "consent": (t_consent, None),
    "which_button": (t_which_button, _two_orders),
    "progress": (t_progress, lambda r: _two(r, 4)),
    "badge_tab": (t_badge_tab, lambda r: _two(r, 4)),
    "amount_check": (t_amount_check, None),
    "radio_selected": (t_radio_selected, _n_two),
    "toggle": (t_toggle, None),
    "banner": (t_banner, lambda r: _two(r, 3)),
}
HELDOUT_TEMPLATES = {"toggle", "banner"}
SPLIT_ORDER = ("eval", "dev", "train")  # 先に作る分割ほど、後の分割の組数に左右されない
SEED_OFFSET = {"train": 0, "eval": 1, "dev": 2}

# 1組を作るための試行の上限。族が尽きたら止める（際限なく再試行しない）。
MAX_PAIR_ATTEMPTS = 256


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _file_sha(path):
    with open(path, "rb") as f:
        return _sha(f.read())


def pixel_key(img):
    """ファイル名や PNG のメタデータを無視し、実際の RGB 画素だけで比較する（大きさも含める）。"""
    return img.size, hashlib.sha256(img.tobytes()).digest()


def body_key(img, bar_h):
    """タイトルバーより下の画素の鍵（タイトルバーだけ違う画面は同じ鍵になる）。"""
    body = img.crop((0, bar_h, img.width, img.height))
    return "px:" + _sha(f"{body.size}".encode() + body.tobytes())


def text_key(template, texts):
    return "tx:" + _sha(json.dumps([template, texts], ensure_ascii=False).encode())


def family_key(template, texts):
    """数字を 0 にそろえた本文の文字列（タイトルバーは入れない）。数字だけ違う画面も同じ族。"""
    norm = [re.sub(r"[0-9０-９]", "0", t) for t in texts]
    return "fam:" + _sha(json.dumps([template, norm], ensure_ascii=False).encode())


def render_pair(name, scene_seed, fonts, arg, split):
    fn, _pick = TEMPLATES[name]
    out = []
    for v in (0, 1):
        # 両側を同じ背景から描き始める。variant は判定対象だけ変える。
        c = Canvas(random.Random(scene_seed), fonts)
        c.split = split
        q, gold = fn(c, v) if arg is None else fn(c, v, arg)
        out.append((c, q, gold))
    return out


def make(split, n_pairs, seed, out_root, *, used=None, blocked=None, published_root=None):
    """1つの分割を作る。used: 全分割で一意にする content_keys（更新する）。blocked: ほかの分割の family_keys（触れない）。
    戻り: (rows, この分割の family_keys)"""
    rng = random.Random(seed)
    names = [k for k in TEMPLATES if split == "eval" or k not in HELDOUT_TEMPLATES]
    used = set() if used is None else used
    blocked = set() if blocked is None else blocked
    fams_here = set()
    img_dir = os.path.join(out_root, split)
    published_dir = os.path.join(published_root if published_root is not None else out_root, split)
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for i in range(n_pairs):
        name = names[i % len(names)]
        _fn, pick = TEMPLATES[name]
        fonts = FONTS_HELDOUT if (split == "eval" and i % 2 == 1) else FONTS_TRAIN
        pair_id = f"{split}-{i:05d}-{name}"
        for _ in range(MAX_PAIR_ATTEMPTS):
            scene_seed = rng.getrandbits(64)
            arg = pick(rng) if pick else None
            variants = render_pair(name, scene_seed, fonts, arg, split)
            (c0, q0, g0), (c1, q1, g1) = variants
            if c0.img.size != c1.img.size or c0.app != c1.app or c0.title_name != c1.title_name or q0 != q1 or g0 == g1:
                raise RuntimeError(f"対照ペアの背景・設問・正解が不整合: {pair_id}")
            if pixel_key(c0.img) == pixel_key(c1.img) or body_key(c0.img, c0.bar_h) == body_key(c1.img, c1.bar_h):
                continue
            content = {body_key(c0.img, c0.bar_h), body_key(c1.img, c1.bar_h),
                       text_key(name, c0.texts), text_key(name, c1.texts)}
            fams = {family_key(name, c0.texts), family_key(name, c1.texts)}
            if content & used or fams & blocked:
                continue
            break
        else:
            raise RuntimeError(f"{pair_id}: ほかと重ならない対照ペアを作れなかった。生成する組数を減らすか、語彙を増やしてください。")
        used.update(content)
        fams_here.update(fams)
        state_app = c0.app if not c0.anonymous else "業務アプリ"
        state = f"{state_app}のスクリーンショット。利用者の指示に沿って、画面の状態を判断する。"
        for v, (c, q, gold) in enumerate(variants):
            tags = set(c.tags)
            if c.small:
                tags.add("small_text")
            if c.anonymous:
                tags.add("anonymous_ui")
            filename = f"{pair_id}-{v}.png"
            c.img.save(os.path.join(img_dir, filename), optimize=True)
            path = os.path.join(published_dir, filename)
            rows.append({"id": f"{pair_id}-{v}", "pair_id": pair_id, "template": name, "split": split,
                         "font": fonts[0] if len(fonts) == 1 else "train_fonts",
                         "heldout_template": name in HELDOUT_TEMPLATES,
                         "images": [os.path.relpath(path, ROOT)], "state": state, "q": q, "type": q["type"],
                         "gold": gold, "family": min(fams), "family_keys": sorted(fams),
                         "content_keys": sorted(content), "eval_tags": sorted(tags),
                         "layout": {"size": list(c.img.size), "theme": c.theme_name, "font_file": c.font_file}})
    with open(os.path.join(out_root, f"{split}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows, fams_here


def family_overlaps(by_split: dict) -> list[dict]:
    """分割をまたぐ family_keys / content_keys（空なら分離できている）。行に残した鍵だけで調べる（画像は読まない）。"""
    owner, out = {}, []
    for split, rows in by_split.items():
        for r in rows:
            for k in list(r.get("family_keys", [])) + list(r.get("content_keys", [])):
                o = owner.setdefault(k, (split, r["pair_id"]))
                if o[0] != split:
                    out.append({"key": k, "splits": [o[0], split], "pairs": [o[1], r["pair_id"]]})
    return out


def generate(stage, published_root, counts, seed):
    """stage に全分割を作る（eval → dev → train）。戻り: {split: rows}"""
    used, blocked, by_split = set(), set(), {}
    for split in SPLIT_ORDER:
        rows, fams = make(split, counts[split], seed + SEED_OFFSET[split], stage, used=used, blocked=blocked,
                          published_root=published_root)
        blocked |= fams
        by_split[split] = rows
    bad = family_overlaps(by_split)
    if bad:
        raise RuntimeError(f"分割をまたぐ族がある: {bad[:3]}")
    return by_split


def _nonempty(path):
    return os.path.isdir(path) and bool(os.listdir(path))


def build_screens(out_root, train_pairs, eval_pairs, seed, *, dev_pairs=40, replace=False):
    """隣の作業フォルダに全部を作ってから、out_root をフォルダごと差し替える（新旧の混在を防ぐ）。
    out_root に中身があれば、replace=True のときだけ <out_root>.old-<時刻> に退避して差し替える（消さない）。"""
    out_root = os.path.abspath(out_root)
    if os.path.exists(out_root) and not os.path.isdir(out_root):
        raise FileExistsError(f"{out_root} はフォルダではない")
    if _nonempty(out_root) and not replace:
        raise FileExistsError(f"{out_root} には既に中身がある。新旧の混在を防ぐため書かない（別の --out か --replace）")
    parent = os.path.dirname(out_root)
    os.makedirs(parent, exist_ok=True)
    counts = {"train": train_pairs, "dev": dev_pairs, "eval": eval_pairs}
    stage = tempfile.mkdtemp(prefix=f".{os.path.basename(out_root)}.staging-", dir=parent)
    try:
        by_split = generate(stage, out_root, counts, seed)
        man = {"version": VERSION, "seed": seed, "pairs": counts, "order": list(SPLIT_ORDER),
               "rows": {k: len(v) for k, v in by_split.items()},
               "families": {k: len({f for r in v for f in r["family_keys"]}) for k, v in by_split.items()},
               "templates": {k: sorted({r["template"] for r in v}) for k, v in by_split.items()},
               "jsonl_sha256": {k: _file_sha(os.path.join(stage, f"{k}.jsonl")) for k in by_split},
               "cross_split_overlaps": 0}
        with open(os.path.join(stage, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(man, f, ensure_ascii=False, indent=1)
        moved = None
        if os.path.isdir(out_root):
            if _nonempty(out_root):
                moved = f"{out_root}.old-{time.strftime('%Y%m%d-%H%M%S')}"
                os.rename(out_root, moved)
            else:
                os.rmdir(out_root)
        os.rename(stage, out_root)
        return by_split, moved
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "screens-v3"))
    ap.add_argument("--train-pairs", type=int, default=420)
    ap.add_argument("--dev-pairs", type=int, default=40)
    ap.add_argument("--eval-pairs", type=int, default=90)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--replace", action="store_true", help="中身のある --out を <out>.old-<時刻> に退避して差し替える")
    a = ap.parse_args()
    if min(a.train_pairs, a.dev_pairs, a.eval_pairs) < 0:
        ap.error("組数は 0 以上を指定してください")
    try:
        by_split, moved = build_screens(a.out, a.train_pairs, a.eval_pairs, a.seed, dev_pairs=a.dev_pairs,
                                        replace=a.replace)
    except FileExistsError as e:
        raise SystemExit(str(e))
    if moved:
        print(f"古い出力は {moved} に退避した")
    for split in SPLIT_ORDER:
        rows = by_split[split]
        print(f"{split}: {len(rows)} 問（{len(rows) // 2} 組、族 {len({f for r in rows for f in r['family_keys']})}）"
              f" → {os.path.join(a.out, split + '.jsonl')}")


if __name__ == "__main__":
    main()
