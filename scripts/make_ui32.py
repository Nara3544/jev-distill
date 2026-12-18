"""Issue #11 追記の補助テスト ui32（日本語の業務画面 16 枚 × A/B 対応 2 通り = 32 問）を作る。評価専用。

    .venv-h2o/bin/python scripts/make_ui32.py                 # data/ui32/ に作る（既にあれば止まる）
    .venv-h2o/bin/python scripts/make_ui32.py --replace       # 古い data/ui32 を data/ui32.old-<時刻> に退避して作り直す
    .venv-h2o/bin/python scripts/eval_h2o_student.py --name base --sets ui32            # ふるいだけ
    .venv-h2o/bin/python scripts/eval_h2o_student.py --name s1 --adapter ... --sets ja,screens,val,val_kl,jeval,ui32 --compare ...

作るもの: <out>/eval.jsonl（32 行）、<out>/<画面>.png（16 枚）、<out>/manifest.json（行・画像・書体のハッシュ、
設計検査、近道の検算、shim で採った候補名・ラベル・プロンプトの指紋）。設計は jevdistill/ui32.py。

- ダウンロードなし、モデルの重みは読まない。shim（models/<model>/h2o_lightning_shim.py）があれば問いの文字列だけ作って
  候補名・ラベルの並びを確かめる（無ければ manifest に shim_checked=false と残し、評価時の検査に任せる）。
- 画素の検査: 緑枠だけ違う 2 枚はカードの枠の帯の外で、正解位置だけ違う 2 枚はカードの値の欄の外で、画素が完全に同じ。
- 学習・教師・再生・best 選びには使わない（train_h2o_student.py は data/ui32 を読まない）。外へ配らない。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import ui32  # noqa: E402

FONT_DIR = "/System/Library/Fonts"
FONT_REGULAR = os.path.join(FONT_DIR, "ヒラギノ角ゴシック W3.ttc")
FONT_BOLD = os.path.join(FONT_DIR, "ヒラギノ角ゴシック W6.ttc")

W, H = 960, 600
BG, BAR, PANEL, TEXT, SUB = (246, 247, 249), (52, 58, 64), (255, 255, 255), (33, 37, 41), (108, 117, 125)
GREEN, NEUTRAL = (25, 135, 84), (173, 181, 189)
CARDS = {"left": (40, 110, 460, 560), "right": (500, 110, 920, 560)}
RADIUS, RING = 14, 6
FRAME_BAND = 24   # 枠の帯（角の丸みを含む）: カードの外周からこの幅の中だけが緑枠で変わる
VALUE_INSET = (30, 92, 30, 30)  # 値の欄: カードの中で、見出しより下


def frame_band_boxes():
    """緑枠の有無で変わり得る範囲（カードの外周から FRAME_BAND の帯）。"""
    out = []
    for x0, y0, x1, y1 in CARDS.values():
        out.append(((x0, y0, x1, y1), (x0 + FRAME_BAND, y0 + FRAME_BAND, x1 - FRAME_BAND, y1 - FRAME_BAND)))
    return out


def value_boxes():
    """正解の位置で変わり得る範囲（カードの値の欄）。"""
    l, t, r, b = VALUE_INSET
    return [(x0 + l, y0 + t, x1 - r, y1 - b) for x0, y0, x1, y1 in CARDS.values()]


def render(sc, fonts):
    from PIL import Image, ImageDraw, ImageFont

    regular, bold = fonts
    f = lambda path, px: ImageFont.truetype(path, px)  # noqa: E731
    spec = ui32.BUSINESSES[sc["business"]]
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 44], fill=BAR)
    d.text((16, 10), "業務システム", font=f(regular, 18), fill=(255, 255, 255))
    d.text((40, 62), spec["heading"], font=f(bold, 24), fill=TEXT)
    for side, (x0, y0, x1, y1) in CARDS.items():
        ring = GREEN if side == sc["green_side"] else NEUTRAL
        d.rounded_rectangle([x0, y0, x1, y1], radius=RADIUS, fill=PANEL, outline=ring, width=RING)
        d.text((x0 + 36, y0 + 36), ui32.CARD_TITLES[side], font=f(bold, 22), fill=(67, 81, 100))
        card = sc["cards"][side]
        for i, (name, fmt) in enumerate(spec["fields"]):
            y = y0 + 100 + i * 110
            d.text((x0 + 36, y), name, font=f(regular, 18), fill=SUB)
            d.text((x0 + 36, y + 30), fmt(card[name]), font=f(bold, 34), fill=TEXT)
    return im


def _masked(im, boxes, holes=()):
    """boxes を塗りつぶした（holes は元に戻した）写し。比較で「この範囲だけ違う」を確かめるため。"""
    from PIL import ImageDraw

    out = im.copy()
    d = ImageDraw.Draw(out)
    for box in boxes:
        d.rectangle(box, fill=(0, 0, 0))
    for box in holes:
        out.paste(im.crop(box), box[:2])
    return out


def pixel_checks(images):
    """images: screen → PIL。緑枠・正解位置の違いが、それぞれ決まった範囲の外に漏れていないか。問題の一覧。"""
    problems = []
    bands = frame_band_boxes()
    outer, inner = [o for o, _ in bands], [i for _, i in bands]
    for b in ui32.BUSINESSES:
        for c in ui32.SIDES:
            a, z = images[ui32.screen_id(b, c, "left")], images[ui32.screen_id(b, c, "right")]
            if a.tobytes() == z.tobytes():
                problems.append(f"緑枠だけ違うはずの 2 枚が同じ: {b} c={c}")
            if _masked(a, outer, inner).tobytes() != _masked(z, outer, inner).tobytes():
                problems.append(f"緑枠の違いが枠の帯の外にある: {b} c={c}")
        for g in ui32.SIDES:
            a, z = images[ui32.screen_id(b, "left", g)], images[ui32.screen_id(b, "right", g)]
            if a.tobytes() == z.tobytes():
                problems.append(f"正解位置だけ違うはずの 2 枚が同じ: {b} g={g}")
            if _masked(a, value_boxes()).tobytes() != _masked(z, value_boxes()).tobytes():
                problems.append(f"正解位置の違いが値の欄の外にある: {b} g={g}")
    return problems


def shim_records(rows, model_dir):
    """shim で問いの文字列を作り、候補名・ラベル・プロンプト文字列の指紋を返す（モデルの重みは読まない）。"""
    from jevdistill.h2o_prompt import H2OPrompt

    pr = H2OPrompt(model_dir)
    out = []
    for r in rows:
        text, names, labels = pr.image_prompt(r["state"], r["q"], len(r["images"]))
        out.append(dict(id=r["id"], ui32=r["ui32"], names=list(names), labels=list(labels),
                        prompt=hashlib.sha256(text.encode("utf-8")).hexdigest()))
    return out


def build(out, fonts, model_dir=None, replace=False, log=print):
    out = os.path.abspath(out)
    if os.path.exists(out) and os.listdir(out) and not replace:
        raise SystemExit(f"{out} に中身がある。作り直すなら --replace（古いものは退避して消さない）")
    for path in fonts:
        if not os.path.exists(path):
            raise SystemExit(f"書体が無い: {path}（--font / --font-bold で指定）")
    screens = ui32.design()
    rel = lambda sc: os.path.relpath(os.path.join(out, sc["screen"] + ".png"), ROOT)  # noqa: E731
    rows = ui32.make_rows(screens, rel)
    problems = ui32.check_design(rows)
    shortcuts = ui32.shortcut_report(rows)
    if shortcuts != ui32.EXPECTED_SHORTCUTS:
        problems.append(f"近道の検算が想定と違う: {shortcuts}")
    images = {sc["screen"]: render(sc, fonts) for sc in screens}
    problems += pixel_checks(images)
    shim = {"shim_checked": False}
    if model_dir and os.path.exists(os.path.join(model_dir, "h2o_lightning_shim.py")):
        recs = shim_records(rows, model_dir)
        shim_problems = ui32.check_prompts(recs)
        problems += shim_problems
        shim = {"shim_checked": True, "model_dir": os.path.relpath(model_dir, ROOT),
                "names": {r["id"]: r["names"] for r in recs}, "labels": recs[0]["labels"],
                "prompt_text_sha256": {r["id"]: r["prompt"] for r in recs}}
    if problems:
        raise SystemExit("ui32 の検査に失敗（何も書いていない）:\n  " + "\n  ".join(problems))
    parent = os.path.dirname(out)
    os.makedirs(parent, exist_ok=True)
    stage = tempfile.mkdtemp(prefix=".ui32-", dir=parent)
    try:
        hashes = {}
        for sc in screens:
            path = os.path.join(stage, sc["screen"] + ".png")
            images[sc["screen"]].save(path)
            hashes[rel(sc)] = ui32.sha256_file(path)
        rows_path = os.path.join(stage, "eval.jsonl")
        with open(rows_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        import PIL

        man = dict(version=ui32.VERSION, rows=len(rows), screens=len(screens), rows_sha256=ui32.sha256_file(rows_path),
                   images=hashes, fonts={os.path.basename(p): ui32.sha256_file(p) for p in fonts},
                   pillow=PIL.__version__, design_checks="pass", pixel_checks="pass", shortcuts=shortcuts, **shim,
                   use="evaluation only: never train, teacher, replay or best selection")
        with open(os.path.join(stage, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(man, f, ensure_ascii=False, indent=1)
        moved = None
        if os.path.exists(out):
            moved = f"{out}.old-{time.strftime('%Y%m%d-%H%M%S')}"
            os.replace(out, moved)
        os.replace(stage, out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    log(f"ui32: {len(rows)} 問 / {len(screens)} 画面 → {out}" + (f"（旧版は {moved}）" if moved else ""))
    log(json.dumps(shortcuts, ensure_ascii=False))
    return out, moved


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "ui32"))
    ap.add_argument("--font", default=FONT_REGULAR)
    ap.add_argument("--font-bold", default=FONT_BOLD)
    ap.add_argument("--shim-model", default=os.path.join(ROOT, "models", "h2o-lightning-4b-8bit"),
                    help="shim で候補名を確かめるモデルのフォルダ（重みは読まない）。空にすると確かめない")
    ap.add_argument("--replace", action="store_true")
    a = ap.parse_args()
    build(a.out, (a.font, a.font_bold), a.shim_model or None, a.replace)


if __name__ == "__main__":
    main()
