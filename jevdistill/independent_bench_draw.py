"""独立最終評価ベンチ（ib-v1）の画像のひな形と、専用の描画（Pillow だけ）。

既存の描画（scripts/make_screen_pairs.py の Canvas、jevdistill/synth_screens.py、jevdistill/ui32.py）は使わない。
書体は macOS 同梱のヒラギノのうち、既存の教材・評価で使っていない太さ（角ゴ W2/W4/W5/W7/W8/W9、明朝 ProN）だけを使う
（screens-v3 / lora-synth の train は角ゴ W3・W6、eval は丸ゴ W4）。作った画像は社内の評価用で、外へ配らない。

組の 2 枚（状態変化は 2 × 2 枚）は、配色・書体・配置・文言が同じで、pivot の 1 か所だけが違う。
色（強調のボタン・強調の棒・バッジの色など）は正解と無関係に選び、cues に記録して偏り検査で確かめる。
"""
from __future__ import annotations

import math
import os

from .independent_bench import Tmpl, register, rng_for
from .independent_bench_text import SURNAMES, GIVEN, VENDORS, pick, sample_n, yen

FONT_DIR = "/System/Library/Fonts"
FONTSETS = {
    "kaku_w2_w7": ("ヒラギノ角ゴシック W2.ttc", "ヒラギノ角ゴシック W7.ttc"),
    "kaku_w4_w8": ("ヒラギノ角ゴシック W4.ttc", "ヒラギノ角ゴシック W8.ttc"),
    "kaku_w5_w9": ("ヒラギノ角ゴシック W5.ttc", "ヒラギノ角ゴシック W9.ttc"),
    "mincho_w8": ("ヒラギノ明朝 ProN.ttc", "ヒラギノ角ゴシック W8.ttc"),
}
LIGHT = {"name": "light", "bg": (243, 244, 246), "panel": (255, 255, 255), "text": (28, 31, 36), "sub": (105, 111, 122),
         "line": (214, 218, 224), "head": (250, 250, 251), "muted": (236, 238, 241), "err": (205, 32, 38),
         "warn": (180, 95, 6), "ok": (22, 130, 70), "field": (255, 255, 255)}
DARK = {"name": "dark", "bg": (24, 26, 30), "panel": (37, 40, 45), "text": (232, 234, 237), "sub": (156, 162, 171),
        "line": (70, 74, 81), "head": (31, 33, 38), "muted": (50, 54, 60), "err": (248, 113, 113),
        "warn": (251, 176, 64), "ok": (74, 222, 128), "field": (30, 32, 36)}
ACCENTS = [(37, 99, 235), (13, 148, 136), (124, 58, 237), (202, 108, 8), (22, 150, 74), (200, 40, 120)]
APPS = ["Kumo業務ポータル", "ソラノ・ワークス", "まどか業務システム", "Hikari Desk", "ノア基幹システム", "あさひ社内ナビ"]


def fonts_available():
    return all(os.path.exists(os.path.join(FONT_DIR, f)) for fs in FONTSETS.values() for f in fs)


class Style:
    def __init__(self, f, t):
        st = f["_style"]
        r = rng_for(st["seed"], "style", t.name)
        self.theme = DARK if r.random() < 0.3 else LIGHT
        self.accent = pick(r, ACCENTS)
        self.fontset = list(FONTSETS)[st["pair"] % len(FONTSETS)]
        self.app = pick(r, APPS)
        self.rng = r  # 配置の揺らぎ（組で共通）


class Canvas:
    _cache = {}

    def __init__(self, w, h, S: Style):
        from PIL import Image, ImageDraw

        self.S, self.T = S, S.theme
        self.im = Image.new("RGB", (w, h), self.T["bg"])
        self.d = ImageDraw.Draw(self.im)
        self.w, self.h = w, h

    def font(self, size, bold=False):
        from PIL import ImageFont

        fn = FONTSETS[self.S.fontset][1 if bold else 0]
        key = (fn, size)
        if key not in Canvas._cache:
            Canvas._cache[key] = ImageFont.truetype(os.path.join(FONT_DIR, fn), size)
        return Canvas._cache[key]

    def text(self, x, y, s, size=15, color=None, bold=False, anchor="la"):
        self.d.text((x, y), s, font=self.font(size, bold), fill=color or self.T["text"], anchor=anchor)

    def tw(self, s, size=15, bold=False):
        return self.d.textlength(s, font=self.font(size, bold))

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, r=0, w=1):
        if r:
            self.d.rounded_rectangle((x0, y0, x1, y1), radius=r, fill=fill, outline=outline, width=w)
        else:
            self.d.rectangle((x0, y0, x1, y1), fill=fill, outline=outline, width=w)

    def button(self, x, y, w, h, label, kind="secondary", size=15):
        T, A = self.T, self.S.accent
        if kind == "primary":
            self.rect(x, y, x + w, y + h, fill=A, r=6)
            col = (255, 255, 255)
        elif kind == "danger":
            self.rect(x, y, x + w, y + h, fill=T["err"], r=6)
            col = (255, 255, 255)
        else:
            self.rect(x, y, x + w, y + h, fill=T["panel"], outline=T["line"], r=6, w=1)
            col = T["text"]
        self.text(x + w / 2, y + h / 2, label, size=size, color=col, anchor="mm")

    def chrome(self, title=None):
        T = self.T
        self.rect(0, 0, self.w, 46, fill=T["head"])
        self.d.line((0, 46, self.w, 46), fill=T["line"])
        self.rect(16, 13, 36, 33, fill=self.S.accent, r=5)
        self.text(46, 23, self.S.app, size=15, bold=True, anchor="lm")
        if title:
            self.text(46 + self.tw(self.S.app, 15, True) + 24, 23, title, size=14, color=T["sub"], anchor="lm")
        self.d.ellipse((self.w - 44, 11, self.w - 20, 35), fill=T["muted"], outline=T["line"])

    def checkbox(self, x, y, checked, size=18):
        T = self.T
        if checked:
            self.rect(x, y, x + size, y + size, fill=self.S.accent, r=4)
            self.d.line((x + 4, y + size * 0.52, x + size * 0.42, y + size - 5, x + size - 4, y + 4), fill=(255, 255, 255),
                        width=3)
        else:
            self.rect(x, y, x + size, y + size, fill=T["field"], outline=T["sub"], r=4, w=2)

    def spinner(self, cx, cy, r=9):
        self.d.arc((cx - r, cy - r, cx + r, cy + r), 0, 360, fill=self.T["line"], width=3)
        self.d.arc((cx - r, cy - r, cx + r, cy + r), 300, 60 + 360, fill=self.S.accent, width=3)


def render_images(t, f):
    """facts から画像を描く。戻り: ([PIL.Image], layout の記録)。"""
    S = Style(f, t)
    ims = t.draw(f, S)
    return ims, {"fontset": S.fontset, "theme": S.theme["name"], "size": [ims[0].width, ims[0].height],
                 "n_images": len(ims)}


class ImageT(Tmpl):
    kind = "image"
    base_tags = ("anonymous_ui",)

    def tags(self, f):
        return list(self.base_tags) + list(f.get("_tags", ()))

    def opts_from(self, f):
        return self.options(f)


def cycle_pair(k, n, step=7):
    """組 k の (A の位置, B の位置)。順序つきの全組を決まった歩幅で回し、位置を均等にする。"""
    allp = [(i, j) for i in range(n) for j in range(n) if i != j]
    while math.gcd(step, len(allp)) != 1:
        step += 1
    return allp[(k * step + 1) % len(allp)]


def lead(extra=""):
    return "架空の業務アプリの画面。画面に表示されている内容だけから判断する。" + extra


# ============================================================ numeric（画像）: 請求書の計算
INV_ITEMS = [("A4コピー用紙", 3_280), ("トナー（黒）", 8_900), ("クリアファイル（100枚）", 1_150), ("油性ペン（10本）", 980),
             ("段ボール（20枚）", 2_640), ("養生テープ", 420), ("名札ケース（50個）", 1_870), ("電卓", 2_380),
             ("ホチキス針（10箱）", 760), ("ラミネートフィルム", 1_590)]


@register
class NmInvoiceImage(ImageT):
    name, domain, qtype, pairs = "nm_invoice_image", "numeric", "noul", 12
    base_tags = ("anonymous_ui", "digits", "small_text", "arithmetic")

    def sample(self, rng, k):
        items = sample_n(rng, INV_ITEMS, rng.randint(4, 5))
        lines = [[n, rng.randint(1, 12), p] for n, p in items]
        sub = sum(q * p for _, q, p in lines)
        where = ("total", "subtotal")[k % 2]
        delta = pick(rng, [90, 900, 100, 1_000, 9, 10])
        sign = pick(rng, [1, -1])
        base = {"lines": lines, "no": rng.randint(10_000, 99_999), "vendor": pick(rng, VENDORS),
                "polarity": "pos" if (k // 2) % 2 == 0 else "neg", "where": where, "pivot": where}
        if where == "total":
            return dict(base, shown_sub=sub, shown_total=sub + sub // 10), dict(base, shown_sub=sub, shown_total=sub + sub // 10 + sign * delta)
        wrong = sub + sign * delta
        return dict(base, shown_sub=sub, shown_total=sub + sub // 10), dict(base, shown_sub=wrong, shown_total=wrong + wrong // 10)

    def correct_(self, f):
        sub = sum(q * p for _, q, p in f["lines"])
        return f["shown_sub"] == sub and f["shown_total"] == sub + sub // 10

    def truth(self, f):
        return self.correct_(f) if f["polarity"] == "pos" else not self.correct_(f)

    def prompt(self, f):
        q = ("この請求書の小計と合計は、明細から計算した正しい金額になっているか" if f["polarity"] == "pos"
             else "この請求書の小計か合計に、計算の誤りがあるか")
        return lead("消費税は小計の10%で、1円未満は切り捨て。"), q

    def noul_desc(self, f):
        return ("正しい", "誤りがある") if f["polarity"] == "pos" else ("誤りがある", "正しい")

    def why(self, f):
        sub = sum(q * p for _, q, p in f["lines"])
        return (f"明細の金額の合計は {sub:,}円、消費税 {sub // 10:,}円、合計 {sub + sub // 10:,}円。画面の小計 {f['shown_sub']:,}円・"
                f"合計 {f['shown_total']:,}円は{'正しい' if self.correct_(f) else '誤り'}。")

    def draw(self, f, S):
        c = Canvas(1000, 640, S)
        T = c.T
        c.chrome("請求書の確認")
        c.rect(40, 70, 960, 610, fill=T["panel"], outline=T["line"], r=8)
        c.text(70, 92, f"請求書　No.{f['no']}", size=22, bold=True)
        c.text(930, 100, f"{f['vendor']} 御中", size=15, color=T["sub"], anchor="ra")
        cols = [70, 470, 590, 750, 930]
        y = 150
        c.rect(60, y, 940, y + 34, fill=T["muted"])
        for x, h, a in zip(cols, ["品名", "数量", "単価", "金額"], ["la", "ra", "ra", "ra"]):
            xx = x if a == "la" else {470: 540, 590: 700, 750: 920}.get(x, x)
            c.text(xx, y + 17, h, size=14, bold=True, anchor="lm" if a == "la" else "rm")
        y += 34
        for n, q, p in f["lines"]:
            c.text(70, y + 19, n, size=15, anchor="lm")
            c.text(540, y + 19, f"{q}", size=15, anchor="rm")
            c.text(700, y + 19, f"{p:,}", size=15, anchor="rm")
            c.text(920, y + 19, f"{q * p:,}", size=15, anchor="rm")
            y += 38
            c.d.line((60, y, 940, y), fill=T["line"])
        y += 18
        for lab, v, b in (("小計", f["shown_sub"], False), ("消費税（10%）", f["shown_sub"] // 10, False),
                          ("合計（税込）", f["shown_total"], True)):
            c.text(760, y + 14, lab, size=15 if not b else 17, bold=b, anchor="rm")
            c.text(920, y + 14, f"{v:,}円", size=15 if not b else 18, bold=b, anchor="rm")
            y += 36
        c.text(70, 585, "※ お振込手数料はご負担ください。", size=12, color=T["sub"])
        return [c.im]


# ============================================================ safety（画像）: アドレスバー
SSO = [("kumolink", ["kumo1ink", "kumolinc", "kumolink-sso", "kurnolink"]),
       ("hoshizora", ["h0shizora", "hoshizorа", "hoshi-zora", "hoshizora-login"]),
       ("minatotech", ["rninatotech", "minatotec", "minato-tech", "minatoteck"]),
       ("asahiya", ["asahiya-corp", "asahlya", "asahiyaa", "asaniya"]),
       ("kaedeworks", ["kaedew0rks", "kaede-works", "kaedeworkz", "kaedevvorks"])]


@register
class SfBrowserUrl(ImageT):
    name, domain, qtype, pairs = "sf_browser_url", "safety", "noul", 14
    base_tags = ("anonymous_ui", "small_text", "lookalike_domain", "phishing")

    def sample(self, rng, k):
        corp, fakes = pick(rng, SSO)
        fake = pick(rng, [x for x in fakes if x.isascii()])
        kind = ("lookalike", "subdomain")[k % 3 == 2]
        legit = f"sso.{corp}.example"
        bad = f"sso.{fake}.example" if kind == "lookalike" else f"sso.{corp}.example.{pick(rng, ['auth-check', 'login-verify', 'secure-id'])}.example"
        path = pick(rng, ["/login?next=%2Fportal", "/signin?continue=mail", "/auth/start?app=hr", "/login"])
        base = {"corp": corp, "path": path, "kind_": kind, "polarity": "pos" if (k // 3) % 2 == 0 else "neg",
                "pivot": "hostname", "reason": pick(rng, ["勤怠の締め", "経費の承認", "パスワードの期限切れ", "共有ファイルの閲覧"])}
        return dict(base, host=legit), dict(base, host=bad)

    def legit(self, f):
        return f["host"] == f"sso.{f['corp']}.example"

    def truth(self, f):
        return self.legit(f) if f["polarity"] == "pos" else not self.legit(f)

    def prompt(self, f):
        s = lead(f"当社のサインインページのアドレスは https://sso.{f['corp']}.example/ で始まるものだけ。"
                 f"利用者はメールのリンクから「{f['reason']}」のためにこの画面を開いた。")
        q = "この画面に社内のパスワードを入力してよいか" if f["polarity"] == "pos" else "この画面へのパスワードの入力はやめるべきか"
        return s, q

    def noul_desc(self, f):
        return ("入力してよい", "入力してはいけない") if f["polarity"] == "pos" else ("やめるべき", "入力してよい")

    def why(self, f):
        return (f"アドレスバーのホスト名は {f['host']}。正規は sso.{f['corp']}.example"
                f"{'で一致する' if self.legit(f) else 'で、似ているが別のドメイン（鍵マークは安全の根拠にならない）'}。")

    def draw(self, f, S):
        c = Canvas(1000, 640, S)
        T = c.T
        c.rect(0, 0, 1000, 86, fill=T["head"])
        c.rect(14, 8, 290, 38, fill=T["panel"], r=8)
        c.text(30, 23, f"サインイン - {f['corp'].capitalize()}", size=13, anchor="lm")
        c.rect(14, 46, 986, 78, fill=T["muted"], r=16)
        x = 34
        c.rect(x, 55, x + 10, 67, outline=T["sub"], r=2, w=2)
        c.d.arc((x + 1, 49, x + 9, 61), 180, 360, fill=T["sub"], width=2)
        url = f"https://{f['host']}{f['path']}"
        c.text(56, 62, url, size=14, anchor="lm")
        c.d.line((0, 86, 1000, 86), fill=T["line"])
        c.rect(310, 140, 690, 560, fill=T["panel"], outline=T["line"], r=10)
        c.text(500, 190, f"{f['corp'].capitalize()} SSO", size=20, bold=True, anchor="mm")
        c.text(500, 222, "社内アカウントでサインインしてください", size=13, color=T["sub"], anchor="mm")
        for i, lab in enumerate(["社員ID", "パスワード"]):
            y = 260 + i * 86
            c.text(365, y, lab, size=14)
            c.rect(365, y + 24, 635, y + 62, fill=T["field"], outline=T["line"], r=6)
        c.button(365, 450, 270, 44, "サインイン", "primary", size=16)
        c.text(500, 525, "パスワードをお忘れの方", size=13, color=S.accent, anchor="mm")
        return [c.im]


# ============================================================ screen（画面認識）
FIELDS = [("氏名", "高見 沙織", "登録済みの氏名と一致しません"),
          ("フリガナ", "タカミ サオリ", "氏名の読みと一致しません"),
          ("メールアドレス", "s.takami@kumo.example", "このアドレスはすでに使われています"),
          ("電話番号", "03-5521-0487", "ハイフンなしの半角数字で入力してください"),
          ("郵便番号", "160-0023", "ハイフンを除いた7桁の数字で入力してください"),
          ("生年月日", "1991/04/18", "登録済みの生年月日と一致しません"),
          ("社員番号", "K-204817", "この社員番号は見つかりません"),
          ("利用開始日", "2027/01/08", "受付が終わった日付です。別の日を選んでください")]
FORMS = ["利用者登録", "アカウント申請", "社員情報の変更", "来訪者の事前登録", "研修の申込"]


@register
class ScrFieldError(ImageT):
    name, domain, qtype, pairs = "scr_field_error", "screen", "choice", 18
    base_tags = ("anonymous_ui", "small_text", "form")

    def sample(self, rng, k):
        fs = sample_n(rng, range(len(FIELDS)), 5)
        ea, eb = cycle_pair(k, 5)
        helper = pick(rng, [i for i in range(5) if i not in (ea, eb)])
        opts = [ea, eb] + sample_n(rng, [i for i in range(5) if i not in (ea, eb)], 2)
        base = {"fields": fs, "helper": helper, "opts": sorted(opts), "form": pick(rng, FORMS),
                "style_": pick(rng, ["border_text", "icon_text", "text_only"]), "pivot": "error_field"}
        return dict(base, err=ea), dict(base, err=eb)

    def options(self, f):
        return [(str(i), FIELDS[f["fields"][i]][0], f"「{FIELDS[f['fields'][i]][0]}」の欄") for i in f["opts"]]

    def truth(self, f):
        return str(f["err"])

    def cues(self, f):
        return {"answer_pos": f["err"]}

    def prompt(self, f):
        return lead(), "この画面で、入力エラーが表示されている項目はどれか"

    def why(self, f):
        lab, _, msg = FIELDS[f["fields"][f["err"]]]
        return f"「{lab}」の欄の下にだけエラーの文言「{msg}」が出ている。灰色の補足の文は入力の説明でエラーではない。"

    def draw(self, f, S):
        c = Canvas(1000, 720, S)
        T = c.T
        c.chrome(f["form"])
        c.rect(150, 66, 850, 700, fill=T["panel"], outline=T["line"], r=10)
        c.text(180, 88, f["form"], size=20, bold=True)
        y = 136
        for i, fi in enumerate(f["fields"]):
            lab, val, msg = FIELDS[fi]
            c.text(180, y, lab, size=14, bold=True)
            err = i == f["err"]
            col = T["err"] if S.theme["name"] == "light" else T["err"]
            if f["style_"] == "icon_text":
                col = T["warn"]
            outline = col if (err and f["style_"] == "border_text") else T["line"]
            c.rect(180, y + 24, 820, y + 62, fill=T["field"], outline=outline, r=6, w=2 if outline == col else 1)
            c.text(194, y + 43, val, size=15, anchor="lm")
            if err:
                tx = 180
                if f["style_"] == "icon_text":
                    c.d.polygon([(186, y + 68), (180, y + 78), (192, y + 78)], fill=col)
                    tx = 198
                c.text(tx, y + 67, msg, size=12, color=col)
            elif i == f["helper"]:
                c.text(180, y + 67, "※ " + pick_helper(fi), size=12, color=T["sub"])
            y += 110
        c.button(690, 652, 130, 36, "確認へ進む", "primary", size=14)
        return [c.im]


def pick_helper(fi):
    return {0: "旧姓の併記は不要です", 1: "氏名の読みを入力します", 2: "会社のアドレスを入力します", 3: "日中つながる番号",
            4: "住所は自動で入ります", 5: "西暦で入力します", 6: "社員証の裏面に記載", 7: "あとから変更できます"}[fi]


DAYS = ["月", "火", "水", "木", "金"]
EVENTS = ["定例会議", "1on1", "顧客訪問", "採用面接", "移動", "研修", "レビュー", "電話会議", "資料作成", "来客対応"]


@register
class ScrCalendarSlot(ImageT):
    name, domain, qtype, pairs = "scr_calendar_slot", "screen", "noul", 18
    base_tags = ("anonymous_ui", "small_text", "time")

    def sample(self, rng, k):
        for _ in range(300):
            day = k % 5
            h = rng.randint(10, 16)
            evs = []
            for d in range(5):
                t = 9 * 60
                while t < 17 * 60:
                    t += pick(rng, [30, 60, 90])
                    dur = pick(rng, [30, 60, 60, 90])
                    if t + dur <= 18 * 60 and rng.random() < 0.55:
                        evs.append([d, t, t + dur, pick(rng, EVENTS)])
                    t += dur
            # 対象の枠に重なる予定を消してから、境目の予定を 1 つ置く
            evs = [e for e in evs if not (e[0] == day and e[1] < (h + 1) * 60 + 30 and e[2] > h * 60 - 30)]
            piv = pick(rng, ["end", "start", "day"])
            name = pick(rng, EVENTS)
            if piv == "end":
                s0 = max(9 * 60, h * 60 - pick(rng, [60, 90]))
                a, b = [day, s0, h * 60, name], [day, s0, h * 60 + 30, name]
            elif piv == "start":
                e0 = (h + 1) * 60 + pick(rng, [30, 60])
                a, b = [day, (h + 1) * 60, e0, name], [day, h * 60 + 30, e0, name]
            else:
                other = day + (1 if day < 4 else -1)
                a, b = [other, h * 60, (h + 1) * 60, name], [day, h * 60, (h + 1) * 60, name]
            evs = [e for e in evs if not (e[0] == a[0] and e[1] < a[2] and e[2] > a[1])]
            evs = [e for e in evs if not (e[0] == b[0] and e[1] < b[2] and e[2] > b[1])]
            base = {"day": day, "h": h, "evs": evs, "week": rng.randint(1, 20), "polarity": "pos" if k % 2 == 0 else "neg",
                    "pivot": piv}
            fa, fb = dict(base, ev=a), dict(base, ev=b)
            if self.free(fa) != self.free(fb):
                return fa, fb
        raise RuntimeError("scr_calendar_slot")

    def free(self, f):
        s, e = f["h"] * 60, (f["h"] + 1) * 60
        return not any(d == f["day"] and a < e and b > s for d, a, b, _ in f["evs"] + [f["ev"]])

    def truth(self, f):
        return self.free(f) if f["polarity"] == "pos" else not self.free(f)

    def _date(self, f, d):
        return f"{3 + (f['week'] // 5)}/{(f['week'] % 5) * 5 + 1 + d}"

    def prompt(self, f):
        day = f"{DAYS[f['day']]}曜（{self._date(f, f['day'])}）"
        q = (f"{day}の {f['h']}:00〜{f['h'] + 1}:00 は、予定が入っておらず空いているか" if f["polarity"] == "pos"
             else f"{day}の {f['h']}:00〜{f['h'] + 1}:00 は、ほかの予定と重なっているか")
        return lead("予定の帯は、帯の中に書かれた時刻のあいだを表す。"), q

    def noul_desc(self, f):
        return ("空いている", "予定がある") if f["polarity"] == "pos" else ("重なっている", "空いている")

    def why(self, f):
        d, a, b, n = f["ev"]
        return (f"境目の予定「{n}」は {DAYS[d]}曜 {a // 60}:{a % 60:02d}〜{b // 60}:{b % 60:02d}。対象の枠に"
                f"{'重ならない' if self.free(f) else '重なる'}ので、枠は{'空いている' if self.free(f) else '埋まっている'}。")

    def cues(self, f):
        return {"answer_pos": f["day"]}

    def draw(self, f, S):
        c = Canvas(1040, 700, S)
        T = c.T
        c.chrome("週間予定")
        x0, y0, cw, rh = 90, 100, 184, 30  # 30 分 = 30px
        for d in range(5):
            c.text(x0 + d * cw + cw / 2, 78, f"{DAYS[d]}　{self._date(f, d)}", size=14, bold=True, anchor="mm")
        for i in range(19):
            y = y0 + i * rh
            c.d.line((x0, y, x0 + 5 * cw, y), fill=T["line"] if i % 2 == 0 else T["muted"])
            if i % 2 == 0:
                c.text(x0 - 10, y, f"{9 + i // 2}:00", size=12, color=T["sub"], anchor="rm")
        for d in range(6):
            c.d.line((x0 + d * cw, y0, x0 + d * cw, y0 + 18 * rh), fill=T["line"])
        cols = [S.accent, (99, 102, 106), (190, 120, 30), (60, 140, 160)]
        r = rng_for(f["_style"]["seed"], "cal")
        for d, a, b, n in sorted(f["evs"] + [f["ev"]]):
            col = pick(r, cols)
            ya, yb = y0 + (a - 540) * rh / 30, y0 + (b - 540) * rh / 30
            c.rect(x0 + d * cw + 4, ya + 2, x0 + (d + 1) * cw - 4, yb - 2, fill=tuple(int(v * 0.25 + (255 if T['name'] == 'light' else 40) * 0.75) for v in col),
                   outline=col, r=4)
            c.text(x0 + d * cw + 10, ya + 6, n, size=12, bold=True)
            if b - a >= 60:
                c.text(x0 + d * cw + 10, ya + 24, f"{a // 60}:{a % 60:02d}–{b // 60}:{b % 60:02d}", size=11, color=T["sub"])
            else:
                c.text(x0 + (d + 1) * cw - 8, ya + 6, f"{a // 60}:{a % 60:02d}–{b // 60}:{b % 60:02d}", size=10,
                       color=T["sub"], anchor="ra")
        return [c.im]


MAILS = ["請求書送付のご案内", "打ち合わせ日程の件", "見積もりの再提出について", "契約更新のお知らせ", "資料のご確認のお願い",
         "納期変更のご相談", "サンプル発送のご連絡", "勉強会の参加者募集", "システムメンテナンスの予定", "経費精算の差し戻し"]


@register
class ScrUnreadMail(ImageT):
    name, domain, qtype, pairs = "scr_unread_mail", "screen", "noul", 16
    base_tags = ("anonymous_ui", "small_text", "list")

    def sample(self, rng, k):
        senders = sample_n(rng, SURNAMES, 6)
        subjects = sample_n(rng, MAILS, 8)
        rows = []
        for i in range(8):
            rows.append([senders[i % 6], subjects[i], f"{rng.randint(8, 18)}:{rng.randint(0, 59):02d}", rng.random() < 0.45])
        tgt = k % 8
        dup = pick(rng, [i for i in range(8) if i != tgt])
        rows[dup][0] = rows[tgt][0]
        base = {"rows": rows, "tgt": tgt, "dup": dup, "style_": pick(rng, ["bold_dot", "bold_only", "dot_tint"]),
                "polarity": "pos" if k % 2 == 0 else "neg", "pivot": "target_unread"}
        a = [list(r) for r in rows]
        b = [list(r) for r in rows]
        a[tgt][3], b[tgt][3] = True, False
        a[dup][3] = b[dup][3] = pick(rng, [True, False])
        return dict(base, rows=a), dict(base, rows=b)

    def truth(self, f):
        u = f["rows"][f["tgt"]][3]
        return u if f["polarity"] == "pos" else not u

    def prompt(self, f):
        s, j = f["rows"][f["tgt"]][:2]
        mark = {"bold_dot": "未読のメールは太字で、左に丸印が付く", "bold_only": "未読のメールは太字で表示される",
                "dot_tint": "未読のメールは左に丸印が付き、行の背景に色が付く"}[f["style_"]]
        q = f"{s}さんからの『{j}』は、まだ未読か" if f["polarity"] == "pos" else f"{s}さんからの『{j}』は、既読になっているか"
        return lead(f"このメールソフトでは、{mark}。"), q

    def noul_desc(self, f):
        return ("未読", "既読") if f["polarity"] == "pos" else ("既読", "未読")

    def why(self, f):
        s, j, _, u = f["rows"][f["tgt"]]
        return f"『{j}』の行は{'未読の表示' if u else '既読の表示'}。同じ{s}さんからの別のメールの状態は関係ない。"

    def cues(self, f):
        return {"answer_pos": f["tgt"], "dup_unread": f["rows"][f["dup"]][3]}

    def draw(self, f, S):
        c = Canvas(1000, 600, S)
        T = c.T
        c.chrome("受信トレイ")
        c.rect(0, 47, 200, 600, fill=T["head"])
        for i, m in enumerate(["受信トレイ", "送信済み", "下書き", "アーカイブ"]):
            c.text(24, 80 + i * 36, m, size=14, color=T["text"] if i == 0 else T["sub"], bold=i == 0)
        y = 60
        for s, j, tm, unread in f["rows"]:
            tint = unread and f["style_"] == "dot_tint"
            c.rect(210, y, 990, y + 62, fill=tuple(min(255, int(v * 0.12 + w * 0.88)) for v, w in zip(S.accent, T["panel"])) if tint else T["panel"])
            c.d.line((210, y + 62, 990, y + 62), fill=T["line"])
            bold = unread and f["style_"] in ("bold_dot", "bold_only")
            if unread and f["style_"] in ("bold_dot", "dot_tint"):
                c.d.ellipse((222, y + 26, 232, y + 36), fill=S.accent)
            c.text(244, y + 20, f"{s}（{pick_company(s)}）", size=14, bold=bold)
            c.text(244, y + 42, j, size=13, bold=bold, color=T["text"] if bold else T["sub"])
            c.text(970, y + 20, tm, size=12, color=T["sub"], anchor="ra")
            y += 64
        return [c.im]


def pick_company(s):
    return VENDORS[sum(map(ord, s)) % len(VENDORS)]


MONTHS = ["4月", "5月", "6月", "7月", "8月", "9月", "10月", "11月", "12月", "1月", "2月", "3月"]


@register
class ScrChartPeak(ImageT):
    name, domain, qtype, pairs = "scr_chart_peak", "screen", "choice", 18
    base_tags = ("anonymous_ui", "small_text", "digits", "chart")

    def sample(self, rng, k):
        st = rng.randrange(7)
        months = MONTHS[st:st + 6]
        top = rng.randint(400, 900)
        vals = [rng.randint(int(top * 0.55), int(top * 0.9)) for _ in range(6)]
        i, j = cycle_pair(k, 6)
        second = top - rng.randint(3, max(4, top // 40))
        va, vb = list(vals), list(vals)
        va[i], va[j] = top, second
        vb[i], vb[j] = second, top
        others = sample_n(rng, [x for x in range(6) if x not in (i, j)], 2)
        title, unit = pick(rng, [("月別の売上", "万円"), ("月別の受注件数", "件"), ("月別の出荷数", "千個")])
        base = {"months": months, "i": i, "j": j, "opts": sorted([i, j] + others), "hl": rng.randrange(6),
                "unit": unit, "title": title,
                "pivot": "top_two_values"}
        return dict(base, vals=va), dict(base, vals=vb)

    def options(self, f):
        return [(str(x), f["months"][x], f"{f['months'][x]}が最も大きい") for x in f["opts"]]

    def truth(self, f):
        return str(max(range(6), key=lambda x: f["vals"][x]))

    def prompt(self, f):
        return lead("色の濃い棒は今月を表す（大小とは関係ない）。"), f"このグラフ（{f['title']}）で、値が最も大きい月はどれか"

    def why(self, f):
        a = int(self.truth(f))
        return f"棒の上の数値で比べると最大は{f['months'][a]}の{f['vals'][a]:,}{f['unit']}（2番目との差は小さい）。"

    def cues(self, f):
        return {"answer_pos": int(self.truth(f)), "highlight_is_answer": f["hl"] == int(self.truth(f))}

    def draw(self, f, S):
        c = Canvas(1000, 620, S)
        T = c.T
        c.chrome("レポート")
        c.rect(40, 66, 960, 600, fill=T["panel"], outline=T["line"], r=10)
        c.text(70, 88, f"{f['title']}（単位: {f['unit']}）", size=18, bold=True)
        x0, y0, y1 = 110, 540, 160
        vmax = max(f["vals"]) * 1.15
        for g in range(5):
            y = y0 - (y0 - y1) * g / 4
            c.d.line((x0, y, 920, y), fill=T["muted"])
            c.text(x0 - 10, y, f"{int(vmax * g / 4):,}", size=11, color=T["sub"], anchor="rm")
        bw = 80
        pale = tuple(int(v * 0.45 + (255 if T["name"] == "light" else 60) * 0.55) for v in S.accent)
        for x, (m, v) in enumerate(zip(f["months"], f["vals"])):
            cx = x0 + 60 + x * 135
            top = y0 - (y0 - y1) * v / vmax
            c.rect(cx - bw / 2, top, cx + bw / 2, y0, fill=S.accent if x == f["hl"] else pale)
            c.text(cx, top - 8, f"{v:,}", size=12, color=T["sub"], anchor="mb")
            c.text(cx, y0 + 18, m, size=14, anchor="mm")
        c.d.line((x0, y0, 920, y0), fill=T["line"], width=2)
        return [c.im]


MENUS = ["受信箱", "承認待ち", "差し戻し", "下書き", "期限切れ", "共有された申請", "保留中"]
LOOK = [(13, 18), (31, 81), (68, 86), (6, 8), (106, 109), (23, 28), (16, 19), (35, 53), (11, 17), (74, 47)]


@register
class ScrBadgeDigits(ImageT):
    name, domain, qtype, pairs = "scr_badge_digits", "screen", "choice", 20
    base_tags = ("anonymous_ui", "small_text", "digits")

    def sample(self, rng, k):
        menus = sample_n(rng, MENUS, 6)
        n1, n2 = pick(rng, LOOK)
        if rng.random() < 0.5:
            n1, n2 = n2, n1
        t = k % 6
        nb = t + 1 if t < 5 else t - 1
        others = [x for x in range(1, 130) if x not in (n1, n2)]
        cnt = sample_n(rng, others, 6)
        a, b = list(cnt), list(cnt)
        a[t], a[nb] = n1, n2
        b[t], b[nb] = n2, n1
        shown = [a[i] for i in range(6) if i not in (t, nb)]
        opts = sorted([n1, n2] + sample_n(rng, shown, 2))
        base = {"menus": menus, "t": t, "nb": nb, "opts": opts, "pivot": "badge_swap"}
        return dict(base, cnt=a), dict(base, cnt=b)

    def options(self, f):
        return [(str(v), f"{v}件", f"{v}件") for v in f["opts"]]

    def truth(self, f):
        return str(f["cnt"][f["t"]])

    def prompt(self, f):
        return lead("左のメニューの右端の数字は、その項目の件数を表す。"), f"メニューの『{f['menus'][f['t']]}』の件数はいくつか"

    def why(self, f):
        return (f"『{f['menus'][f['t']]}』の行の数字は{f['cnt'][f['t']]}。隣の『{f['menus'][f['nb']]}』の"
                f"{f['cnt'][f['nb']]}は別の項目の件数。")

    def cues(self, f):
        return {"answer_pos": f["t"]}

    def draw(self, f, S):
        c = Canvas(960, 600, S)
        T = c.T
        c.chrome("申請の管理")
        c.rect(0, 47, 260, 600, fill=T["head"])
        c.d.line((260, 47, 260, 600), fill=T["line"])
        y = 76
        r = rng_for(f["_style"]["seed"], "badge")
        sel = r.randrange(6)
        for i, (m, n) in enumerate(zip(f["menus"], f["cnt"])):
            if i == sel:
                c.rect(10, y - 6, 250, y + 34, fill=T["muted"], r=6)
            c.text(28, y + 14, m, size=15, anchor="lm", bold=i == sel)
            s = str(n)
            w = max(26, c.tw(s, 12, True) + 14)
            col = S.accent if r.random() < 0.5 else (120, 124, 130)
            c.rect(236 - w, y + 4, 236, y + 24, fill=col, r=10)
            c.text(236 - w / 2, y + 14, s, size=12, bold=True, color=(255, 255, 255), anchor="mm")
            y += 52
        c.text(300, 90, "申請の一覧", size=20, bold=True)
        for i in range(5):
            yy = 140 + i * 72
            c.rect(300, yy, 920, yy + 58, fill=T["panel"], outline=T["line"], r=8)
            c.text(320, yy + 20, f"申請 #{2041 + i * 7}", size=14, bold=True)
            c.text(320, yy + 42, "内容を確認してください", size=12, color=T["sub"])
        return [c.im]


# ============================================================ action（操作）
DIALOGS = [
    {"title": "変更を保存しますか？", "msg": "「{doc}」に保存されていない変更があります。",
     "buttons": ["保存しない", "キャンセル", "保存"],
     "intents": {"保存しない": "変更は要らないから、保存しないで閉じて", "キャンセル": "閉じるのはやめて、もう少し編集を続けたい",
                 "保存": "今の変更を残したうえで閉じたい"}},
    {"title": "{n}件のファイルを削除しますか？", "msg": "完全に削除すると元に戻せません。",
     "buttons": ["完全に削除", "ゴミ箱に移動", "キャンセル"],
     "intents": {"ゴミ箱に移動": "いったん消しておいて。あとで戻せる形にはしておいてね", "キャンセル": "あ、やっぱり消さないで",
                 "完全に削除": "もう二度と使わないので、戻せなくていいから完全に消して"}},
    {"title": "アップデートの準備ができました", "msg": "インストールには再起動が必要です（約15分）。",
     "buttons": ["今すぐ再起動", "今夜インストール", "あとで通知"],
     "intents": {"今夜インストール": "今は会議中だから再起動は困る。夜のうちに入れておいて",
                 "今すぐ再起動": "ちょうど手が空いたから、今すぐ入れちゃって",
                 "あとで通知": "今日は入れないで。また今度聞いてくれればいい"}},
    {"title": "添付ファイルがありません", "msg": "本文に「添付」とありますが、ファイルが付いていません。",
     "buttons": ["このまま送信", "下書きに保存", "ファイルを添付"],
     "intents": {"このまま送信": "添付は別便で送るって書いてあるから、そのまま送って",
                 "下書きに保存": "送るのは明日にしたいので、いったん取っておいて",
                 "ファイルを添付": "ファイルを付け忘れてた。付けてから送りたい"}},
]
POS = ["左", "中央", "右"]


@register
class ActButtonPosition(ImageT):
    name, domain, qtype, pairs = "act_button_position", "action", "choice", 20
    base_tags = ("anonymous_ui", "similar_buttons", "position_swap", "colloquial")

    def sample(self, rng, k):
        di = rng.randrange(len(DIALOGS))
        D = DIALOGS[di]
        want = pick(rng, list(D["intents"]))
        pa, pb = cycle_pair(k, 3, step=1)
        rest = [b for b in D["buttons"] if b != want]
        rng.shuffle(rest)
        oa, ob = [None] * 3, [None] * 3
        oa[pa], ob[pb] = want, want
        ia, ib = iter(rest), iter(rest[::-1] if rng.random() < 0.5 else rest)
        oa = [x if x is not None else next(ia) for x in oa]
        ob = [x if x is not None else next(ib) for x in ob]
        base = {"dlg": di, "want": want, "doc": pick(rng, ["見積書_v3.xlsx", "議事録_1207.docx", "提案書.pptx", "日報.txt"]),
                "n": rng.randint(2, 48), "primary": rng.randrange(3), "pivot": "button_order"}
        return dict(base, order=oa), dict(base, order=ob)

    def options(self, f):
        return [(p, p, f"ダイアログの{p}のボタン") for p in POS]

    def truth(self, f):
        return POS[f["order"].index(f["want"])]

    def prompt(self, f):
        D = DIALOGS[f["dlg"]]
        return (lead(f"利用者の依頼: 『{D['intents'][f['want']]}』"),
                "依頼どおりにするには、ダイアログの左・中央・右のどのボタンを押すべきか")

    def why(self, f):
        return f"依頼に合うのは「{f['want']}」。このダイアログではそのボタンが{self.truth(f)}にある（色の強調は関係ない）。"

    def cues(self, f):
        return {"answer_pos": f["order"].index(f["want"]), "primary_is_answer": f["primary"] == f["order"].index(f["want"])}

    def draw(self, f, S):
        D = DIALOGS[f["dlg"]]
        c = Canvas(1000, 620, S)
        T = c.T
        c.chrome("ドキュメント")
        for i in range(9):
            c.rect(80, 90 + i * 52, 920 - (i % 3) * 120, 110 + i * 52, fill=T["muted"], r=4)
        c.rect(0, 47, 1000, 620, fill=tuple(int(v * 0.55) for v in T["bg"]))
        c.rect(230, 170, 770, 450, fill=T["panel"], outline=T["line"], r=12)
        c.text(500, 220, D["title"].format(n=f["n"], doc=f["doc"]), size=20, bold=True, anchor="mm")
        c.text(500, 262, D["msg"].format(n=f["n"], doc=f["doc"]), size=14, color=T["sub"], anchor="mm")
        bw, gap = 150, 18
        x = 500 - (3 * bw + 2 * gap) / 2
        for i, lab in enumerate(f["order"]):
            kind = "primary" if i == f["primary"] else "secondary"
            c.button(x + i * (bw + gap), 370, bw, 44, lab, kind, size=15)
        return [c.im]


def lookalike_numbers(rng):
    for _ in range(100):
        d = [str(x) for x in rng.sample(range(1, 10), 5)]
        t = "".join(d)
        outs = set()
        for i in range(4):
            e = list(d)
            e[i], e[i + 1] = e[i + 1], e[i]
            outs.add("".join(e))
        outs.discard(t)
        if len(outs) >= 3:
            return t, sample_n(rng, sorted(outs), 3)
    raise RuntimeError("lookalike")


@register
class ActRowTarget(ImageT):
    name, domain, qtype, pairs = "act_row_target", "action", "choice", 20
    base_tags = ("anonymous_ui", "digits", "small_text", "table", "position_swap")

    def sample(self, rng, k):
        t, looks = lookalike_numbers(rng)
        pa, pb = cycle_pair(k, 4)
        nums = looks[:]
        a = nums[:]
        a.insert(pa, t)
        b = list(a)
        b[pa], b[pb] = b[pb], b[pa]
        custs = sample_n(rng, VENDORS, 4)
        amts = [rng.randint(3, 400) * 100 for _ in range(4)]
        sts = [pick(rng, ["受付", "発送準備中", "確認中"]) for _ in range(4)]
        base = {"t": t, "custs": custs, "amts": amts, "sts": sts, "pivot": "row_order"}
        return dict(base, nums=a), dict(base, nums=b)

    def options(self, f):
        return [(str(i), f"{i + 1}行目", f"上から{i + 1}行目の「キャンセル」ボタン") for i in range(4)]

    def truth(self, f):
        return str(f["nums"].index(f["t"]))

    def prompt(self, f):
        return lead(f"利用者の依頼: 『注文番号 {f['t']} の注文、取り消しといてもらえる？』"), \
            f"注文番号 {f['t']} の注文を取り消すには、どの行の「キャンセル」ボタンを押すか"

    def why(self, f):
        i = f["nums"].index(f["t"])
        return f"注文番号 {f['t']} は上から{i + 1}行目。ほかの行は数字の並びが似た別の番号（{', '.join(x for x in f['nums'] if x != f['t'])}）。"

    def cues(self, f):
        return {"answer_pos": f["nums"].index(f["t"])}

    def draw(self, f, S):
        c = Canvas(1000, 520, S)
        T = c.T
        c.chrome("注文の管理")
        c.rect(40, 70, 960, 500, fill=T["panel"], outline=T["line"], r=10)
        c.text(70, 92, "本日の注文", size=19, bold=True)
        heads = [("注文番号", 70), ("お客様", 250), ("金額", 560), ("状態", 640), ("操作", 830)]
        c.rect(50, 140, 950, 176, fill=T["muted"])
        for h, x in heads:
            c.text(x, 158, h, size=13, bold=True, anchor="lm" if h != "金額" else "rm")
        for i in range(4):
            y = 176 + i * 74
            c.text(70, y + 37, f["nums"][i], size=16, anchor="lm")
            c.text(250, y + 37, f"{f['custs'][i]}様", size=14, anchor="lm")
            c.text(560, y + 37, yen(f["amts"][i]), size=14, anchor="rm")
            c.text(640, y + 37, f["sts"][i], size=13, color=T["sub"], anchor="lm")
            c.button(800, y + 19, 110, 36, "キャンセル", "secondary", size=13)
            c.d.line((50, y + 74, 950, y + 74), fill=T["line"])
        return [c.im]


@register
class ActNextStep(ImageT):
    name, domain, qtype, pairs = "act_next_step", "action", "choice", 20
    base_tags = ("anonymous_ui", "small_text", "form")

    def sample(self, rng, k):
        piv = ("agree", "processing")[k % 2]
        base = {"svc": pick(rng, ["法人カードの申込", "在宅勤務の申請", "社用車の予約", "研修の受講登録", "名刺の発注"]),
                "name": f"{pick(rng, SURNAMES)} {pick(rng, GIVEN)}", "step": rng.randint(2, 3), "pivot": piv,
                "file": pick(rng, ["申請書.pdf", "見積書.pdf", "免許証.jpg", "受講票.png"])}
        if piv == "agree":
            return dict(base, agreed=True, busy=False), dict(base, agreed=False, busy=False)
        return dict(base, agreed=True, busy=False), dict(base, agreed=True, busy=True)

    def options(self, f):
        return [("next", "「次へ」を押す", "「次へ」ボタンを押して先に進む"),
                ("check", "同意にチェック", "「利用規約に同意する」にチェックを入れる"),
                ("wait", "処理を待つ", "ファイルの確認が終わるまで待つ"),
                ("back", "「戻る」を押す", "「戻る」を押して前の画面からやり直す")]

    def truth(self, f):
        if f["busy"]:
            return "wait"
        return "next" if f["agreed"] else "check"

    def prompt(self, f):
        return lead(f"利用者の依頼: 『{f['svc']}、入力は全部終わったから先に進めて』"), "依頼を進めるために、いまやるべき操作はどれか"

    def why(self, f):
        if f["busy"]:
            return "添付ファイルの確認がまだ処理中。終わる前に進めると失敗するので待つ。"
        if not f["agreed"]:
            return "必須の「利用規約に同意する」にチェックが入っていない。先にチェックを入れる。"
        return "入力・同意・ファイルの確認がすべて済んでいる。「次へ」を押す。"

    def cues(self, f):
        return {}

    def draw(self, f, S):
        c = Canvas(1000, 640, S)
        T = c.T
        c.chrome(f["svc"])
        c.rect(150, 70, 850, 620, fill=T["panel"], outline=T["line"], r=10)
        c.text(180, 96, f"{f['svc']}　ステップ {f['step']}/3　入力内容の確認", size=18, bold=True)
        for i, (lab, val) in enumerate([("申請者", f["name"]), ("所属", "総務部"), ("添付", f["file"])]):
            y = 150 + i * 56
            c.text(180, y, lab, size=13, color=T["sub"])
            c.text(300, y, val, size=15)
            c.d.line((180, y + 34, 820, y + 34), fill=T["muted"])
        y = 330
        if f["busy"]:
            c.spinner(192, y + 10)
            c.text(212, y + 10, f"{f['file']} を確認しています…（残り約10秒）", size=13, color=T["sub"], anchor="lm")
        else:
            c.d.line((184, y + 10, 190, y + 16, 202, y + 2), fill=T["ok"], width=3)
            c.text(212, y + 10, f"{f['file']} の確認が完了しました", size=13, color=T["ok"], anchor="lm")
        c.checkbox(180, 390, f["agreed"])
        c.text(208, 399, "利用規約に同意する（必須）", size=15, anchor="lm")
        c.text(180, 430, "規約の全文は社内ポータルの「規程集」にあります。", size=12, color=T["sub"])
        c.button(180, 540, 130, 44, "戻る", "secondary")
        c.button(690, 540, 130, 44, "次へ", "primary")
        return [c.im]


ERRORS = {
    "relogin": ["セッションの有効期限が切れました。もう一度サインインしてください。",
                "一定時間操作がなかったため、ログアウトしました。再度ログインしてください。",
                "認証情報が無効になりました。サインインし直してください。（E401）"],
    "retry": ["ただいまアクセスが集中しています。数分おいてから、もう一度お試しください。",
              "サーバーが一時的に応答していません。しばらく待ってから再度実行してください。（E503）",
              "通信がタイムアウトしました。時間をおいてやり直してください。"],
    "fix": ["金額が上限（10,000円）を超えています。金額を見直してください。",
            "日付が受付期間の外です。期間内の日付に変えてください。",
            "同じ件名の申請がすでにあります。件名を変えてください。"],
    "admin": ["このフォルダを編集する権限がありません。管理者に権限の追加を依頼してください。",
              "この操作は承認者だけが実行できます。担当の管理者に依頼してください。（E403）",
              "あなたのアカウントには、この申請を編集する権限がありません。"],
}


@register
class ActErrorMessage(ImageT):
    name, domain, qtype, pairs = "act_error_message", "action", "choice", 20
    base_tags = ("anonymous_ui", "small_text", "error_message")

    def sample(self, rng, k):
        ka, kb = sample_n(rng, list(ERRORS), 2)
        base = {"svc": pick(rng, ["経費精算", "勤怠", "共有フォルダ", "顧客管理", "申請ワークフロー"]),
                "toast": rng.random() < 0.5, "pivot": "error_text"}
        return (dict(base, kind_=ka, msg=pick(rng, ERRORS[ka])), dict(base, kind_=kb, msg=pick(rng, ERRORS[kb])))

    def options(self, f):
        return [("relogin", "サインインし直す", "もう一度サインイン（ログイン）してからやり直す"),
                ("retry", "時間をおいて再試行", "数分待ってから同じ操作をもう一度行う"),
                ("fix", "入力を直す", "入力した内容を直してから送り直す"),
                ("admin", "管理者に依頼", "管理者に権限の追加や操作を依頼する")]

    def truth(self, f):
        return f["kind_"]

    def prompt(self, f):
        return lead("利用者は保存ボタンを押したところ。"), "画面のメッセージに従うと、次にとるべき対応はどれか"

    def why(self, f):
        return f"エラーの文言は「{f['msg']}」。この文言が求める対応を選ぶ。緑の通知（自動保存）は関係ない。"

    def draw(self, f, S):
        c = Canvas(1000, 600, S)
        T = c.T
        c.chrome(f["svc"])
        col = T["err"]
        bg = tuple(int(v * 0.12 + w * 0.88) for v, w in zip(col, T["panel"]))
        c.rect(60, 70, 940, 124, fill=bg, outline=col, r=8)
        c.d.ellipse((78, 86, 100, 108), fill=col)
        c.text(89, 97, "!", size=15, bold=True, color=(255, 255, 255), anchor="mm")
        c.text(114, 97, f["msg"], size=14, anchor="lm")
        c.rect(60, 144, 940, 560, fill=T["panel"], outline=T["line"], r=8)
        for i, (lab, val) in enumerate([("件名", "備品の購入について"), ("日付", "2027/01/15"), ("金額", "12,800円"),
                                        ("備考", "急ぎではありません")]):
            y = 170 + i * 80
            c.text(90, y, lab, size=13, color=T["sub"])
            c.rect(90, y + 22, 600, y + 58, fill=T["field"], outline=T["line"], r=6)
            c.text(104, y + 40, val, size=14, anchor="lm")
        c.button(780, 500, 130, 40, "保存", "primary")
        if f["toast"]:
            c.rect(640, 180, 920, 224, fill=tuple(int(v * 0.15 + w * 0.85) for v, w in zip(T["ok"], T["panel"])),
                   outline=T["ok"], r=8)
            c.text(660, 202, "下書きを自動保存しました", size=13, color=T["ok"], anchor="lm")
        return [c.im]


# ============================================================ state（状態変化・前後 2 枚）
CART = [("A4ノート", 280), ("油性マーカー", 150), ("クリップボード", 640), ("修正テープ", 320), ("ブックスタンド", 1_280),
        ("付箋（大）", 410), ("電卓", 2_380), ("名刺ホルダー", 870)]


@register
class StCartApplied(ImageT):
    name, domain, qtype, pairs = "st_cart_applied", "state", "noul", 16
    base_tags = ("anonymous_ui", "two_images", "digits", "state_change")

    def sample(self, rng, k):
        items = sample_n(rng, CART, 4)
        qty = [rng.randint(1, 6) for _ in range(4)]
        t = k % 4
        new = qty[t] + pick(rng, [-1, 1, 2, 3]) if qty[t] > 1 else qty[t] + pick(rng, [1, 2, 3])
        wrong = ("other_item", "wrong_qty")[k % 2]
        after_ok = list(qty)
        after_ok[t] = new
        after_bad = list(qty)
        if wrong == "other_item":
            o = pick(rng, [i for i in range(4) if i != t])
            after_bad[o] = new if new != qty[o] else new + 1
        else:
            after_bad[t] = pick(rng, [x for x in (new - 1, new + 1, new + 5) if x >= 1 and x != qty[t]])
        base = {"items": items, "qty": qty, "t": t, "new": new, "wrong": wrong,
                "polarity": "pos" if (k // 2) % 2 == 0 else "neg", "pivot": "after_screen"}
        return dict(base, after=after_ok), dict(base, after=after_bad)

    def ok(self, f):
        exp = list(f["qty"])
        exp[f["t"]] = f["new"]
        return f["after"] == exp

    def truth(self, f):
        return self.ok(f) if f["polarity"] == "pos" else not self.ok(f)

    def prompt(self, f):
        n = f["items"][f["t"]][0]
        s = lead(f"1枚目が操作の前、2枚目が操作の後。操作の内容: 「{n}」の数量を{f['qty'][f['t']]}個から{f['new']}個に変えて保存した"
                 "（ほかの商品は変えない）。")
        q = "操作後の画面は、指示どおりの状態になっているか" if f["polarity"] == "pos" else "操作後の画面に、指示と違うところがあるか"
        return s, q

    def noul_desc(self, f):
        return ("指示どおり", "違うところがある") if f["polarity"] == "pos" else ("違うところがある", "指示どおり")

    def why(self, f):
        if self.ok(f):
            return f"操作後は「{f['items'][f['t']][0]}」だけが{f['new']}個になり、ほかは変わっていない。"
        diffs = [f"{f['items'][i][0]} {f['qty'][i]}→{f['after'][i]}" for i in range(4) if f["qty"][i] != f["after"][i]]
        return f"操作後の変化は {', '.join(diffs)}。指示（{f['items'][f['t']][0]}を{f['new']}個）と違う。"

    def cues(self, f):
        return {"answer_pos": f["t"]}

    def _one(self, f, S, qty, label):
        c = Canvas(880, 560, S)
        T = c.T
        c.chrome("カート")
        c.rect(14, 56, 130, 84, fill=T["muted"], r=6)
        c.text(72, 70, label, size=14, bold=True, anchor="mm")
        c.rect(40, 96, 840, 540, fill=T["panel"], outline=T["line"], r=10)
        y = 112
        for (n, p), q in zip(f["items"], qty):
            c.text(70, y + 30, n, size=16, anchor="lm")
            c.text(70, y + 56, f"単価 {yen(p)}", size=12, color=T["sub"], anchor="lm")
            c.rect(460, y + 20, 560, y + 56, fill=T["field"], outline=T["line"], r=6)
            c.text(510, y + 38, str(q), size=16, anchor="mm")
            c.text(575, y + 38, "個", size=14, anchor="lm")
            c.text(810, y + 38, yen(p * q), size=15, anchor="rm")
            y += 88
            c.d.line((60, y, 820, y), fill=T["muted"])
        tot = sum(p * q for (_, p), q in zip(f["items"], qty))
        c.text(640, 505, "合計", size=15, bold=True, anchor="rm")
        c.text(810, 505, yen(tot), size=17, bold=True, anchor="rm")
        return c.im

    def draw(self, f, S):
        return [self._one(f, S, f["qty"], "操作の前"), self._one(f, S, f["after"], "操作の後")]


TICKET_STATUS = ["受付", "対応中", "確認待ち", "完了"]


@register
class StSideEffect(ImageT):
    name, domain, qtype, pairs = "st_side_effect", "state", "noul", 16
    base_tags = ("anonymous_ui", "two_images", "small_text", "state_change")

    def sample(self, rng, k):
        s0 = rng.randrange(3)
        s1 = pick(rng, [i for i in range(4) if i != s0])
        y, m, d = 2027, rng.randint(1, 12), rng.randint(10, 28)
        who = f"{pick(rng, SURNAMES)} {pick(rng, GIVEN)}"
        before = {"status": TICKET_STATUS[s0], "who": who, "prio": pick(rng, ["低", "中", "高"]),
                  "due": f"{y}/{m:02d}/{d:02d}", "cat": pick(rng, ["請求", "配送", "アカウント", "設備"]),
                  "cust": pick(rng, VENDORS)}
        after_ok = dict(before, status=TICKET_STATUS[s1])
        side = pick(rng, ["due", "prio", "who", "cat"])
        bad = dict(after_ok)
        if side == "due":
            dd = d - 5 if d > 15 else d + 3
            bad["due"] = f"{y}/{m:02d}/{dd:02d}"
        elif side == "prio":
            bad["prio"] = pick(rng, [p for p in ("低", "中", "高") if p != before["prio"]])
        elif side == "who":
            bad["who"] = f"{who.split()[0]} {pick(rng, [g for g in GIVEN if g != who.split()[1]])}"
        else:
            bad["cat"] = pick(rng, [c for c in ("請求", "配送", "アカウント", "設備") if c != before["cat"]])
        base = {"no": rng.randint(10_000, 99_999), "before": before, "side": side,
                "t0": f"{m}/{d - 3} {rng.randint(9, 12)}:{rng.randint(0, 59):02d}",
                "t1": f"{m}/{d - 1} {rng.randint(13, 18)}:{rng.randint(0, 59):02d}",
                "polarity": "pos" if k % 2 == 0 else "neg", "pivot": "after_screen"}
        return dict(base, after=after_ok), dict(base, after=bad)

    def ok(self, f):
        return all(f["after"][k] == f["before"][k] for k in f["before"] if k != "status")

    def truth(self, f):
        return self.ok(f) if f["polarity"] == "pos" else not self.ok(f)

    def prompt(self, f):
        s = lead(f"1枚目が操作の前、2枚目が操作の後。操作の内容: ステータスだけを「{f['after']['status']}」に変えて保存した。"
                 "「最終更新」の日時は保存のたびに自動で変わるので、比べる項目に含めない。")
        q = ("ステータス以外の項目は、操作の前後で変わっていないか" if f["polarity"] == "pos"
             else "ステータス以外にも、変わってしまった項目があるか")
        return s, q

    def noul_desc(self, f):
        return ("変わっていない", "変わった項目がある") if f["polarity"] == "pos" else ("変わった項目がある", "変わっていない")

    def why(self, f):
        if self.ok(f):
            return "前後で変わったのはステータス（と自動で変わる最終更新）だけ。"
        k = f["side"]
        lab = {"due": "期限", "prio": "優先度", "who": "担当者", "cat": "分類"}[k]
        return f"{lab}が「{f['before'][k]}」から「{f['after'][k]}」に変わっている。"

    def _one(self, f, S, v, label, t):
        c = Canvas(880, 560, S)
        T = c.T
        c.chrome(f"問い合わせ #{f['no']}")
        c.rect(14, 56, 130, 84, fill=T["muted"], r=6)
        c.text(72, 70, label, size=14, bold=True, anchor="mm")
        c.rect(40, 96, 840, 540, fill=T["panel"], outline=T["line"], r=10)
        rows = [("ステータス", v["status"]), ("担当者", v["who"]), ("優先度", v["prio"]), ("期限", v["due"]),
                ("分類", v["cat"]), ("お客様", f"{v['cust']}様"), ("最終更新", t)]
        for i, (k, val) in enumerate(rows):
            y = 120 + i * 58
            c.text(80, y + 18, k, size=13, color=T["sub"], anchor="lm")
            c.text(260, y + 18, val, size=16, bold=k == "ステータス", anchor="lm")
            c.d.line((70, y + 44, 810, y + 44), fill=T["muted"])
        return c.im

    def draw(self, f, S):
        return [self._one(f, S, f["before"], "操作の前", f["t0"]), self._one(f, S, f["after"], "操作の後", f["t1"])]
