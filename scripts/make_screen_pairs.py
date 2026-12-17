"""画像（スクリーンショット風）＋日本語の判断問題を、対照ペアで作る。ダウンロードなし。.venv-h2o（Pillow）で動かす。

対照ペア: 文字（state と問い）はまったく同じで、画像だけが違い、そのせいで正解が変わる2問。
  文字だけでは当てられないので、モデルが画像を読んでいるかを確かめられる（画像を真っ白にした対照も評価で使う）。

作るもの（正解は作り方から決まる。人手のラベルも外部の教材も使わない）:
  data/screens/train.jsonl, data/screens/eval.jsonl と data/screens/<split>/*.png
  各行: id, pair_id, template, split, images（ROOT からの相対パス）, state, q（shim の問い）, type, gold（shim の順）

ペアの両側では、サイズ・テーマ・書体・アプリ名などの背景を共有する。
全分割を通して同じ画像（サイズと RGB 画素が一致）が出たら、ペアごと作り直す。
未見の条件: eval は別の乱数で作り、さらに
  - train に無いひな形（toggle, banner）を eval だけに入れる
  - eval の半分は train で使わない書体（ヒラギノ丸ゴ）で描く
ので、「見たことのない画像・配置・書体」での精度が測れる。

注意: 書体は macOS 同梱のヒラギノを使う。作った画像は社内の評価・学習用で、外へ配らない。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_DIR = "/System/Library/Fonts"
FONTS_TRAIN = ["ヒラギノ角ゴシック W3.ttc", "ヒラギノ角ゴシック W6.ttc"]
FONTS_HELDOUT = ["ヒラギノ丸ゴ ProN W4.ttc"]
SIZES = [(960, 600), (1280, 800), (800, 600), (1024, 640)]
APPS = ["社内の経費精算アプリ", "顧客管理システム", "勤怠管理の画面", "社内ポータル", "請求書の発行ツール", "ファイル共有サービス"]

THEMES = {
    "light": {"bg": (246, 247, 249), "panel": (255, 255, 255), "text": (33, 37, 41), "sub": (108, 117, 125),
              "border": (206, 212, 218), "bar": (52, 58, 64)},
    "dark": {"bg": (30, 32, 36), "panel": (45, 48, 54), "text": (236, 238, 240), "sub": (160, 166, 172),
             "border": (85, 90, 98), "bar": (20, 22, 25)},
}
BLUE, RED, GREEN, GREY, AMBER = (13, 110, 253), (220, 53, 69), (25, 135, 84), (173, 181, 189), (255, 193, 7)


class Canvas:
    def __init__(self, rng, font_files):
        self.w, self.h = rng.choice(SIZES)
        self.theme = THEMES[rng.choice(["light", "light", "dark"])]
        self.img = Image.new("RGB", (self.w, self.h), self.theme["bg"])
        self.d = ImageDraw.Draw(self.img)
        ff = os.path.join(FONT_DIR, rng.choice(font_files))
        self.s = self.w / 960
        self.f = lambda px: ImageFont.truetype(ff, max(10, int(px * self.s)))
        self.rng = rng
        self.app = rng.choice(APPS)

    def chrome(self, title):
        t = self.theme
        self.d.rectangle([0, 0, self.w, int(44 * self.s)], fill=t["bar"])
        self.d.text((int(16 * self.s), int(11 * self.s)), title, font=self.f(18), fill=(255, 255, 255))

    def panel(self, box):
        t = self.theme
        self.d.rounded_rectangle(box, radius=int(10 * self.s), fill=t["panel"], outline=t["border"], width=2)

    def text(self, xy, s, px=18, color=None):
        self.d.text(xy, s, font=self.f(px), fill=color or self.theme["text"])

    def button(self, box, label, fill, fg=(255, 255, 255), outline=None):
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
        self.text((x + int(10 * s), y + int(30 * s)), value, 16)
        if error:
            self.text((x, y + int(62 * s)), error, 14, RED)


def S(c, v):
    return int(v * c.s)


# ---------------------------------------------------------------- ひな形（各 variant で正解が変わる）
def t_save_result(c, v):
    c.chrome(c.app)
    x0, y0 = S(c, 200), S(c, 150)
    c.panel([x0, y0, c.w - x0, y0 + S(c, 220)])
    if v == 0:
        c.d.ellipse([x0 + S(c, 30), y0 + S(c, 40), x0 + S(c, 80), y0 + S(c, 90)], fill=GREEN)
        c.text((x0 + S(c, 100), y0 + S(c, 50)), "保存しました", 24)
        c.text((x0 + S(c, 100), y0 + S(c, 95)), "変更内容はすべて反映されています。", 16, c.theme["sub"])
    else:
        c.d.ellipse([x0 + S(c, 30), y0 + S(c, 40), x0 + S(c, 80), y0 + S(c, 90)], fill=RED)
        c.text((x0 + S(c, 100), y0 + S(c, 50)), "保存できませんでした", 24, RED)
        c.text((x0 + S(c, 100), y0 + S(c, 95)), "サーバーに接続できません。もう一度お試しください。", 16, c.theme["sub"])
    c.button([c.w - x0 - S(c, 130), y0 + S(c, 160), c.w - x0 - S(c, 30), y0 + S(c, 200)], "閉じる", BLUE)
    q = {"type": "noul", "instructions": "画面を見て答える: 直前の保存は成功したか",
         "criteria": {"true": "保存は成功した", "false": "保存は失敗した"}}
    return q, [1.0, 0.0] if v == 0 else [0.0, 1.0]


def t_send_enabled(c, v):
    c.chrome(c.app + " ― 申請フォーム")
    c.panel([S(c, 120), S(c, 80), c.w - S(c, 120), c.h - S(c, 60)])
    c.field(S(c, 160), S(c, 110), S(c, 400), "件名", "出張旅費の精算")
    c.field(S(c, 160), S(c, 200), S(c, 400), "金額（円）", "" if v == 1 else "12,400")
    by = c.h - S(c, 140)
    if v == 0:
        c.button([S(c, 160), by, S(c, 300), by + S(c, 44)], "送信", BLUE)
    else:
        c.button([S(c, 160), by, S(c, 300), by + S(c, 44)], "送信", GREY, fg=(230, 230, 230))
        c.text((S(c, 320), by + S(c, 12)), "必須項目が未入力です", 15, RED)
    q = {"type": "noul", "instructions": "画面を見て答える: 今、送信ボタンを押せる状態か",
         "criteria": {"true": "押せる（有効）", "false": "押せない（無効）"}}
    return q, [1.0, 0.0] if v == 0 else [0.0, 1.0]


FIELDS = [("name", "氏名", "山田 太郎", "氏名を入力してください"),
          ("email", "メールアドレス", "taro@example", "メールアドレスの形式が正しくありません"),
          ("phone", "電話番号", "03-1234-56", "電話番号の桁数が足りません")]


def t_error_field(c, v, pair_sel):
    c.chrome(c.app + " ― 登録")
    c.panel([S(c, 120), S(c, 70), c.w - S(c, 120), c.h - S(c, 40)])
    bad = pair_sel[v]
    for i, (_k, lab, val, err) in enumerate(FIELDS):
        c.field(S(c, 160), S(c, 100 + 120 * i), S(c, 460), lab, val, err if i == bad else None)
    q = {"type": "choice", "instructions": "画面を見て答える: 入力エラーが出ている欄はどれか",
         "criteria": {k: lab for k, lab, _v, _e in FIELDS}}
    g = [0.0] * 3
    g[bad] = 1.0
    return q, g


def t_consent(c, v):
    c.chrome(c.app + " ― 利用開始")
    c.panel([S(c, 160), S(c, 120), c.w - S(c, 160), S(c, 420)])
    c.text((S(c, 200), S(c, 150)), "ご利用の前に", 22)
    c.text((S(c, 200), S(c, 195)), "利用規約とプライバシーポリシーをお読みください。", 15, c.theme["sub"])
    bx, by = S(c, 200), S(c, 260)
    c.d.rectangle([bx, by, bx + S(c, 26), by + S(c, 26)], outline=c.theme["text"], width=2,
                  fill=BLUE if v == 0 else c.theme["panel"])
    if v == 0:
        c.d.line([bx + S(c, 5), by + S(c, 13), bx + S(c, 11), by + S(c, 20), bx + S(c, 21), by + S(c, 6)],
                 fill=(255, 255, 255), width=max(2, S(c, 3)))
    c.text((bx + S(c, 40), by + S(c, 2)), "利用規約に同意する", 17)
    c.button([S(c, 200), S(c, 330), S(c, 360), S(c, 374)], "次へ", BLUE)
    q = {"type": "noul", "instructions": "画面を見て答える: 利用規約に同意するチェックボックスにチェックが入っているか"}
    return q, [1.0, 0.0] if v == 0 else [0.0, 1.0]


BUTTONS = [("save", "保存", BLUE), ("discard", "保存しない", RED), ("cancel", "キャンセル", GREY)]


def t_which_button(c, v, orders):
    c.chrome(c.app)
    x0, y0 = S(c, 180), S(c, 160)
    c.panel([x0, y0, c.w - x0, y0 + S(c, 230)])
    c.text((x0 + S(c, 30), y0 + S(c, 30)), "変更を保存しますか？", 24)
    c.text((x0 + S(c, 30), y0 + S(c, 75)), "保存しないと、編集内容は失われます。", 16, c.theme["sub"])
    order = orders[v]
    bw, gap = S(c, 150), S(c, 24)
    total = 3 * bw + 2 * gap
    bx = (c.w - total) // 2
    for i, j in enumerate(order):
        _k, lab, col = BUTTONS[j]
        c.button([bx + i * (bw + gap), y0 + S(c, 150), bx + i * (bw + gap) + bw, y0 + S(c, 194)], lab, col)
    pos = order.index(1)  # 「保存しない」の位置
    q = {"type": "choice", "instructions": "やりたいこと: 変更を捨ててウィンドウを閉じる。画面を見て、押すべきボタンの位置を答える",
         "criteria": {"left": "左のボタン", "center": "真ん中のボタン", "right": "右のボタン"}}
    g = [0.0] * 3
    g[pos] = 1.0
    return q, g


LEVELS = ["4分の1未満", "4分の1以上、半分未満", "半分以上、4分の3未満", "4分の3以上"]


def t_progress(c, v, levels):
    c.chrome(c.app + " ― アップロード")
    c.panel([S(c, 140), S(c, 160), c.w - S(c, 140), S(c, 360)])
    lv = levels[v]
    frac = c.rng.uniform(0.04 + 0.25 * lv, 0.21 + 0.25 * lv)
    c.text((S(c, 180), S(c, 190)), "資料.zip をアップロードしています", 18)
    x1, x2, y = S(c, 180), c.w - S(c, 180), S(c, 250)
    c.d.rounded_rectangle([x1, y, x2, y + S(c, 24)], radius=S(c, 12), fill=c.theme["border"])
    c.d.rounded_rectangle([x1, y, x1 + int((x2 - x1) * frac), y + S(c, 24)], radius=S(c, 12), fill=BLUE)
    q = {"type": "score", "instructions": "画面を見て答える: アップロードの進み具合（バーの長さ）", "criteria": LEVELS}
    g = [0.0] * 4
    g[lv] = 1.0
    return q, g


TABS = [("inbox", "受信"), ("notice", "通知"), ("settings", "設定"), ("help", "ヘルプ")]


def t_badge_tab(c, v, sel):
    c.chrome(c.app)
    tw = S(c, 150)
    for i, (_k, lab) in enumerate(TABS):
        x = S(c, 60) + i * (tw + S(c, 10))
        c.d.rounded_rectangle([x, S(c, 70), x + tw, S(c, 116)], radius=S(c, 8), fill=c.theme["panel"],
                              outline=c.theme["border"], width=2)
        c.text((x + S(c, 20), S(c, 82)), lab, 17)
        if i == sel[v]:
            c.d.ellipse([x + tw - S(c, 34), S(c, 62), x + tw - S(c, 6), S(c, 90)], fill=RED)
            c.text((x + tw - S(c, 25), S(c, 64)), str(c.rng.randint(1, 9)), 15, (255, 255, 255))
    c.panel([S(c, 60), S(c, 140), c.w - S(c, 60), c.h - S(c, 40)])
    q = {"type": "choice", "instructions": "画面を見て答える: 未読の赤いバッジが付いているタブはどれか",
         "criteria": {k: lab for k, lab in TABS}}
    g = [0.0] * 4
    g[sel[v]] = 1.0
    return q, g


def t_toggle(c, v):  # eval だけ
    c.chrome(c.app + " ― 設定")
    c.panel([S(c, 140), S(c, 120), c.w - S(c, 140), S(c, 360)])
    c.text((S(c, 180), S(c, 160)), "メール通知", 20)
    c.text((S(c, 180), S(c, 196)), "新しい申請が届いたときにメールで知らせます", 14, c.theme["sub"])
    x, y = c.w - S(c, 280), S(c, 165)
    on = v == 0
    c.d.rounded_rectangle([x, y, x + S(c, 64), y + S(c, 34)], radius=S(c, 17), fill=GREEN if on else GREY)
    kx = x + S(c, 32) if on else x + S(c, 2)
    c.d.ellipse([kx, y + S(c, 2), kx + S(c, 30), y + S(c, 32)], fill=(255, 255, 255))
    q = {"type": "noul", "instructions": "画面を見て答える: メール通知の設定はオンになっているか"}
    return q, [1.0, 0.0] if on else [0.0, 1.0]


BANNERS = [("maintenance", "メンテナンスのお知らせ", BLUE, "12月20日 2:00〜5:00 はご利用いただけません"),
           ("payment_failed", "お支払いに失敗しました", RED, "カードの有効期限をご確認ください"),
           ("none", None, None, None)]


def t_banner(c, v, sel):  # eval だけ
    c.chrome(c.app)
    k = sel[v]
    top = S(c, 60)
    if BANNERS[k][1]:
        _key, title, col, body = BANNERS[k]
        c.d.rectangle([S(c, 40), top, c.w - S(c, 40), top + S(c, 70)], fill=col)
        c.text((S(c, 60), top + S(c, 10)), title, 19, (255, 255, 255))
        c.text((S(c, 60), top + S(c, 40)), body, 14, (255, 255, 255))
    c.panel([S(c, 40), top + S(c, 90), c.w - S(c, 40), c.h - S(c, 30)])
    c.text((S(c, 70), top + S(c, 120)), "ダッシュボード", 22)
    q = {"type": "choice", "instructions": "画面を見て答える: 画面上部に出ているお知らせの種類",
         "criteria": {"maintenance": "メンテナンスの予告", "payment_failed": "支払いの失敗", "none": "お知らせは出ていない"}}
    g = [0.0] * 3
    g[k] = 1.0
    return q, g


def _two(rng, n):
    a, b = rng.sample(range(n), 2)
    return [a, b]


def _two_orders(rng):
    while True:
        o1, o2 = rng.sample(range(3), 3), rng.sample(range(3), 3)
        if o1.index(1) != o2.index(1):
            return [o1, o2]


TEMPLATES = {
    "save_result": (t_save_result, None),
    "send_enabled": (t_send_enabled, None),
    "error_field": (t_error_field, lambda r: _two(r, 3)),
    "consent": (t_consent, None),
    "which_button": (t_which_button, _two_orders),
    "progress": (t_progress, lambda r: _two(r, 4)),
    "badge_tab": (t_badge_tab, lambda r: _two(r, 4)),
    "toggle": (t_toggle, None),
    "banner": (t_banner, lambda r: _two(r, 3)),
}
HELDOUT_TEMPLATES = {"toggle", "banner"}


# 固定レイアウトのひな形は組み合わせが有限。際限なく再試行しない。
MAX_PAIR_ATTEMPTS = 256


def pixel_key(img):
    """ファイル名や PNG のメタデータを無視し、実際の RGB 画素だけで比較する。"""
    return img.size, hashlib.sha256(img.tobytes()).digest()


def make(split, n_pairs, seed, out_root, *, seen=None, published_root=None):
    rng = random.Random(seed)
    names = [k for k in TEMPLATES if split == "eval" or k not in HELDOUT_TEMPLATES]
    if seen is None:
        seen = set()
    img_dir = os.path.join(out_root, split)
    published_dir = os.path.join(published_root if published_root is not None else out_root, split)
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for i in range(n_pairs):
        name = names[i % len(names)]
        fn, pick = TEMPLATES[name]
        fonts = FONTS_HELDOUT if (split == "eval" and i % 2 == 1) else FONTS_TRAIN
        pair_id = f"{split}-{i:05d}-{name}"
        for _ in range(MAX_PAIR_ATTEMPTS):
            scene_seed = rng.getrandbits(64)
            arg = pick(rng) if pick else None
            variants = []
            for v in (0, 1):
                # 両側を同じ背景から描き始める。variant は判定対象だけ変える。
                c = Canvas(random.Random(scene_seed), fonts)
                q, gold = fn(c, v) if arg is None else fn(c, v, arg)
                variants.append((c.img, c.app, q, gold))
            (im0, app0, q0, gold0), (im1, app1, q1, gold1) = variants
            if im0.size != im1.size or app0 != app1 or q0 != q1 or gold0 == gold1:
                raise RuntimeError(f"対照ペアの背景・設問・正解が不整合: {pair_id}")
            keys = {pixel_key(im0), pixel_key(im1)}
            if len(keys) != 2 or keys & seen:
                continue
            break
        else:
            raise RuntimeError(f"{pair_id}: 重複しない対照ペアを作れなかった。生成する組数を減らしてください。")
        seen.update(keys)
        state = f"{app0}のスクリーンショット。利用者の指示に沿って、画面の状態を判断する。"
        for v, (im, _app, q, gold) in enumerate(variants):
            filename = f"{pair_id}-{v}.png"
            im.save(os.path.join(img_dir, filename), optimize=True)
            path = os.path.join(published_dir, filename)
            rows.append({"id": f"{pair_id}-{v}", "pair_id": pair_id, "template": name, "split": split,
                         "font": os.path.basename(fonts[0]) if len(fonts) == 1 else "train_fonts",
                         "heldout_template": name in HELDOUT_TEMPLATES,
                         "images": [os.path.relpath(path, ROOT)], "state": state, "q": q, "type": q["type"],
                         "gold": gold})
    with open(os.path.join(out_root, f"{split}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def build_screens(out_root, train_pairs, eval_pairs, seed):
    out_root = os.path.abspath(out_root)
    os.makedirs(out_root, exist_ok=True)
    seen = set()
    files = []
    specs = (("train", train_pairs, seed), ("eval", eval_pairs, seed + 1))
    # 重複などで生成に失敗しても、以前の画像と JSONL には触らない。
    with tempfile.TemporaryDirectory(prefix=".screens-", dir=out_root) as stage:
        for split, count, split_seed in specs:
            rows = make(split, count, split_seed, stage, seen=seen, published_root=out_root)
            files.extend(os.path.join(split, f"{r['id']}.png") for r in rows)
        for split, _count, _seed in specs:
            os.makedirs(os.path.join(out_root, split), exist_ok=True)
        # 他の用途のファイルは消さず、生成した画像と JSONL のみ入れ替える。
        for name in files + ["train.jsonl", "eval.jsonl"]:
            os.replace(os.path.join(stage, name), os.path.join(out_root, name))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "screens"))
    ap.add_argument("--train-pairs", type=int, default=420)
    ap.add_argument("--eval-pairs", type=int, default=90)
    ap.add_argument("--seed", type=int, default=20261217)
    a = ap.parse_args()
    if a.train_pairs < 0 or a.eval_pairs < 0:
        ap.error("組数は 0 以上を指定してください")
    build_screens(a.out, a.train_pairs, a.eval_pairs, a.seed)
    for split, n in (("train", a.train_pairs), ("eval", a.eval_pairs)):
        print(f"{split}: {2 * n} 問（{n} 組）→ {os.path.join(a.out, split + '.jsonl')}")


if __name__ == "__main__":
    main()
