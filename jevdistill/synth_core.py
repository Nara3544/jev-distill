"""H2O-Lightning-4B 専門 LoRA 向けのローカル教材の自動生成（共通部分）。ダウンロード・モデル・外部 API を使わない。

正解はすべて「自作の合成画面・文章」と「ルール（facts → 正解の純粋関数）」から決める。
Jev / Gemini Decision / 教師モデルの出力は使わない。

6 分野（DOMAINS）と目標の行数（TARGET_ROWS、今回は --scale で小さく作る）:
  screen 1万 / action 1万 / ja_business 2万 / deadline 1万 / safety 5千 / state_change 5千

用語:
  template … 問題のひな形（jevdistill/synth_text.py, synth_screens.py で登録）
  family   … 問題族。ひな形 × 文面の枠（シナリオ・言い回し・表示様式など）。族は eval / dev / train の間で共有しない
  pair     … 近似対照ペア。同じ族・同じ背景で、判定に効く 1 か所だけが違い、正解が変わる 2 問
  gold     … ルールで決まった正解（one-hot）。評価・学習の正解
  target   … 教師の確率分布。生成時は常に null（教師モデルを使わないため）。export で明示したときだけ rule_soft を写す
  rule_soft… gold をルールの確かさ eps だけ平らにした分布（ラベル平滑化。モデルの教師確率ではない）

行の形式（学習・評価の経路と互換）:
  画像（screen / action / state_change）… screens-v3 と同じ: images, state, q（shim の問い）, type, gold（shim の順）,
        pair_id, family, family_keys, content_keys, eval_tags, font, heldout_template
  文字（ja_business / deadline / safety）… data/v2 と同じ共通形式: type, state, question, options（noul は ["true","false"]）,
        option_keys, gold（options の順）, target, source="lora_synth", group_id=族
  共通の追加: domain, template, split, rule（shared / facts / polarity / structure）, rule_soft, label_source="rule"

再現性: 乱数は (seed, split, template) ごとに独立。eval → dev → train の順に作る。
  eval は train / dev の件数にも、ほかの分野を作るかどうかにも左右されない（バイト単位で同じ）。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERSION = "lora-synth-v1"
SOURCE = "lora_synth"
DOMAINS = ("screen", "action", "ja_business", "deadline", "safety", "state_change")
TARGET_ROWS = {"screen": 10000, "action": 10000, "ja_business": 20000, "deadline": 10000, "safety": 5000,
               "state_change": 5000}
IMAGE_DOMAINS = {"screen", "action", "state_change"}
SPLIT_ORDER = ("eval", "dev", "train")
# 族の割り当て（族の鍵のハッシュ順に、先頭から eval → dev → 残りを train）
FAMILY_SHARE = {"eval": 0.2, "dev": 0.1}
DEFAULT_EVAL_PAIRS = 6   # ひな形ごと（固定。train の件数とは独立）
DEFAULT_DEV_PAIRS = 3
DEFAULT_EPS = 0.03
MAX_ATTEMPTS = 120
NOUL_OPTIONS = ["true", "false"]

TEMPLATES: dict = {}


# ---------------------------------------------------------------- ひな形の登録
class Template:
    """kind: "text" | "image"、qtype: "noul" | "choice"。

    families: 族の枠（文字列のタプル）の並び。
    pair(ctx, fam) -> dict:
        shared   : 2 問で共通の値（JSON にできるもの）
        variants : [facts0, facts1]（判定に効く値。JSON にできるもの）
        question : noul は {"pos": 問い, "neg": 否定の問い or None}、choice は 問いの文字列
        options  : choice だけ [(key, 説明), ...]
        cues     : 任意。[cue0, cue1]（偏りの検査に使う手がかりの記録）
        tags     : 任意。評価の区分
    truth(facts, shared) -> noul は bool（pos の問いへの答え）、choice は 正解の key
    render: text は (facts, shared) -> state の文字列、image は (scene_seed, fonts, facts, shared) -> [Canvas, ...]
    dev_only: dev だけに使うひな形（synth_devonly_*.py）。族は全部 dev に入り、train / eval / 類題では作れない。
    note: 何を見てどう判定するかの 1 行（manifest に残す）
    """

    def __init__(self, name, domain, kind, qtype, families, pair, truth, render, eps=DEFAULT_EPS, state=None,
                 dev_only=False, note="", dev_set="v2"):
        assert domain in DOMAINS and kind in ("text", "image") and qtype in ("noul", "choice")
        self.name, self.domain, self.kind, self.qtype = name, domain, kind, qtype
        self.families = [tuple(str(x) for x in f) for f in families]
        if len(set(self.families)) != len(self.families):
            raise ValueError(f"{name}: 族の枠が重複している")
        self.dev_set = dev_set
        self.dev_only, self.note = bool(dev_only), note
        if len(self.families) < 5 and not self.dev_only:
            raise ValueError(f"{name}: 族が少なすぎる（eval / dev / train に分けられない）")
        self.pair, self.truth, self.render, self.eps = pair, truth, render, eps
        self.state = state  # image のときの state 文字列を作る関数 (shared) -> str

    def family_id(self, fam) -> str:
        return f"{self.name}:" + "|".join(fam)


def register(t: Template):
    if t.name in TEMPLATES:
        raise ValueError(f"ひな形の名前が重複: {t.name}")
    TEMPLATES[t.name] = t
    return t


def load_templates(domains=DOMAINS):
    """必要な分野のひな形を読み込む。画像の分野だけ Pillow を要する。"""
    from . import synth_devonly_ja, synth_devonly_text, synth_text  # noqa: F401
    if set(domains) & IMAGE_DOMAINS:
        from . import synth_devonly_screens, synth_screens  # noqa: F401
    return {k: t for k, t in TEMPLATES.items() if t.domain in domains}


def templates_of(domain, dev_only=False):
    """分野のひな形。既定は train / dev / eval に分けるものだけ。dev_only=True で dev 専用のものだけ。"""
    return sorted(k for k, t in TEMPLATES.items() if t.domain == domain and t.dev_only == dev_only)


# ---------------------------------------------------------------- 乱数と族
def rng_for(seed, *parts) -> random.Random:
    """文字列の種は Python 3 で sha512 を通して決まる（プロセスやハッシュの乱択に左右されない）。"""
    return random.Random("|".join(str(p) for p in (VERSION, seed) + parts))


class Ctx:
    """pair() に渡す文脈。pick() で選んだ構造（対照の種類・問いの向きなど）を記録し、類題づくりでは固定できる。"""

    def __init__(self, rng, split, force=None):
        self.rng = rng
        self.split = split
        self.force = dict(force or {})
        self.structure = {}

    def pick(self, name, seq):
        seq = list(seq)
        if name in self.force and self.force[name] in seq:
            v = self.force[name]
        else:
            v = self.rng.choice(seq)
        self.structure[name] = v
        return v


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def family_split(t: Template) -> dict:
    """{split: [族の枠]}。族の鍵のハッシュ順に並べ、先頭から eval・dev を取る（どのひな形も各分割に 1 族以上）。"""
    fams = sorted(t.families, key=lambda f: _h(VERSION + "/" + t.family_id(f)))
    if t.dev_only:
        return {"eval": [], "dev": fams, "train": []}
    n = len(fams)
    ne = max(1, round(n * FAMILY_SHARE["eval"]))
    nd = max(1, round(n * FAMILY_SHARE["dev"]))
    return {"eval": fams[:ne], "dev": fams[ne:ne + nd], "train": fams[ne + nd:]}


# ---------------------------------------------------------------- 正解ベクトル
def gold_vector(t: Template, row_like: dict) -> list:
    """rule（shared / facts / polarity）から正解を計算し直す。行の gold と同じ並び（shim の順 = 行の順）。"""
    rule = row_like["rule"]
    ans = t.truth(rule["facts"], rule["shared"])
    if t.qtype == "noul":
        val = bool(ans) if rule.get("polarity", "pos") == "pos" else (not bool(ans))
        return [1.0, 0.0] if val else [0.0, 1.0]  # true, false の順
    keys = option_keys_of(row_like)
    if ans not in keys:
        raise ValueError(f"{row_like.get('id')}: 正解の key {ans!r} が選択肢にない")
    return [1.0 if k == ans else 0.0 for k in keys]


def option_keys_of(row) -> list:
    if "q" in row:
        c = row["q"].get("criteria")
        return list(c) if isinstance(c, dict) else NOUL_OPTIONS
    return list(row.get("option_keys") or row.get("options"))


def soft_from_gold(gold, eps):
    n = len(gold)
    k = gold.index(max(gold))
    if n < 2 or eps <= 0:
        return list(gold)
    return [1.0 - eps if i == k else eps / (n - 1) for i in range(n)]


# ---------------------------------------------------------------- 鍵（重複・族の分離の検査用）
_DIGITS = re.compile(r"[0-9０-９]")


def text_key(template, payload) -> str:
    return "tx:" + _h(json.dumps([template, payload], ensure_ascii=False))


def skeleton_key(template, texts) -> str:
    """数字を 0 にそろえた本文（数字だけ違う問いは同じ骨格）。族の分離の検査に使う。"""
    return "sk:" + _h(json.dumps([template, [_DIGITS.sub("0", str(x)) for x in texts]], ensure_ascii=False))


def norm_key(state, question) -> str:
    """schema.content_key と同じ正規化（空白・大文字小文字を無視）。学習側の族の鎖づくりと揃える。"""
    t = re.sub(r"\s+", " ", (str(state) + "\n" + str(question)).lower()).strip()
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def publish_path(path):
    """行に書く画像のパス。プロジェクトの中なら ROOT からの相対、外なら絶対（h2o_student.resolve と同じ解釈）。"""
    ap = os.path.abspath(path)
    if ap.startswith(ROOT + os.sep):
        return os.path.relpath(ap, ROOT)
    return ap


# ---------------------------------------------------------------- 1 組を作る
class PairBuilder:
    """1 つのひな形・1 つの分割の組を作る。choice の正解位置は組ごとに順に回して偏りを消す。"""

    def __init__(self, t: Template, split, seed, out_root, published_root, fonts_for=None):
        if t.dev_only and split != "dev":
            raise ValueError(f"{t.name} は dev 専用（{split} では作らない）")
        self.t, self.split, self.seed = t, split, seed
        self.out_root, self.published_root = out_root, published_root
        self.pos_counter = Counter()
        if t.dev_only:  # 族ごとの組が少ないので、正解位置の回し始めをひな形ごとにずらす
            self.pos_counter.update({n: int(_h("pos/" + t.name)[:8], 16) % n for n in range(2, 9)})
        self.fonts_for = fonts_for

    def build(self, rng, fam, pair_id, index, force=None, fonts=None):
        """戻り: (rows, keys) または None（対照になっていない・作れない）。画像は保存しない（save() で保存）。"""
        t = self.t
        ctx = Ctx(rng, self.split, force)
        spec = t.pair(ctx, fam)
        variants = list(spec["variants"])
        cues = list(spec.get("cues") or [{}, {}])
        if len(variants) != 2:
            raise RuntimeError(f"{t.name}: variants は 2 つ")
        shared = spec["shared"]
        truths = [t.truth(f, shared) for f in variants]
        if truths[0] == truths[1]:
            return None
        polarity = "pos"
        if t.qtype == "noul":
            qd = spec["question"]
            if qd.get("neg"):
                polarity = ctx.pick("polarity", ["pos", "neg"])
            qtext = qd[polarity]
        else:
            qtext = spec["question"]
        # 並び順（variant の順を混ぜて、id の末尾と正解を結びつけない）
        order = [0, 1]
        rng.shuffle(order)
        variants = [variants[i] for i in order]
        cues = [cues[i] for i in order]
        truths = [truths[i] for i in order]
        options = None
        if t.qtype == "choice":
            opts = list(spec["options"])
            keys = [k for k, _ in opts]
            if len(set(keys)) != len(keys) or any(tr not in keys for tr in truths):
                raise RuntimeError(f"{t.name}: 選択肢の key が不正 {keys} / {truths}")
            n = len(opts)
            want = self.pos_counter[n] % n
            g0 = truths[0]
            rest = [o for o in opts if o[0] != g0]
            rng.shuffle(rest)
            options = rest[:want] + [o for o in opts if o[0] == g0] + rest[want:]
        rows = []
        for v in (0, 1):
            rule = {"shared": shared, "facts": variants[v], "polarity": polarity, "structure": dict(ctx.structure)}
            row = {"id": f"{pair_id}-{v}", "pair_id": pair_id, "domain": t.domain, "template": t.name,
                   "split": self.split, "family": t.family_id(fam), "type": t.qtype}
            if t.kind == "text":
                state = t.render(variants[v], shared)
                if t.qtype == "noul":
                    row.update(state=state, question=qtext, options=list(NOUL_OPTIONS))
                else:
                    row.update(state=state, question=qtext, options=[d for _, d in options],
                               option_keys=[k for k, _ in options])
                row["source"] = SOURCE
                row["group_id"] = t.family_id(fam)
            else:
                if t.qtype == "noul":
                    q = {"type": "noul", "instructions": qtext}
                else:
                    q = {"type": "choice", "instructions": qtext, "criteria": {k: d for k, d in options}}
                row.update(state=t.state(shared), q=q)
            row["rule"] = rule
            g = gold_vector(t, row)
            row["gold"] = g
            row["target"] = None
            row["rule_soft"] = soft_from_gold(g, t.eps)
            row["label_source"] = "rule"
            cue = dict(cues[v] or {})
            cue["gold_pos"] = g.index(1.0)
            if t.qtype == "noul":
                cue["polarity"] = polarity
            row["cues"] = cue
            row["eval_tags"] = sorted(set(spec.get("tags") or ()))
            rows.append(row)
        if t.kind == "image":
            canv = [t.render(index_seed(self.seed, pair_id), fonts, variants[v], shared) for v in (0, 1)]
            return self._image_keys(rows, canv, fonts)
        return self._text_keys(rows)

    # ---- 文字
    def _text_keys(self, rows):
        t = self.t
        if rows[0]["state"] == rows[1]["state"]:
            return None  # 文章が同じで正解が違う（作り損ない）
        keys = []
        for r in rows:
            ck = {text_key(t.name, [r["state"], r["question"], r["options"]]), "nk:" + norm_key(r["state"], r["question"])}
            fk = {"fam:" + r["family"], skeleton_key(t.name, [r["state"], r["question"]])}
            r["content_keys"] = sorted(ck)
            r["family_keys"] = sorted(fk)
            keys.append((ck, fk))
        return rows, keys, None

    # ---- 画像
    def _image_keys(self, rows, canv, fonts):
        """canv: [[Canvas, ...], [Canvas, ...]]（各問の画像。1 枚目が同じことはある）"""
        t = self.t
        px = []
        for cs in canv:
            px.append([_body_key(c) for c in cs])
        if px[0] == px[1]:
            return None  # 画像が同じで正解が違う
        keys = []
        for r, cs, pk in zip(rows, canv, px):
            texts = [s for c in cs for s in c.texts]
            tags = set(r["eval_tags"])
            for c in cs:
                tags |= set(c.tags)
                if c.small:
                    tags.add("small_text")
                if c.anonymous:
                    tags.add("anonymous_ui")
            if len(cs) > 1:
                tags.add("multi_image")
            r["eval_tags"] = sorted(tags)
            ck = set(pk) | {text_key(t.name, texts)}
            fk = {"fam:" + r["family"], skeleton_key(t.name, texts)}
            r["content_keys"] = sorted(ck)
            r["family_keys"] = sorted(fk)
            r["font"] = fonts[0] if len(fonts) == 1 else "train_fonts"
            r["heldout_template"] = False
            r["layout"] = {"size": list(cs[0].img.size), "theme": cs[0].theme_name, "font_file": cs[0].font_file,
                           "n_images": len(cs)}
            keys.append((ck, fk))
        return rows, keys, canv

    def save(self, rows, canv):
        if canv is None:
            return
        img_dir = os.path.join(self.out_root, self.split)
        pub_dir = os.path.join(self.published_root, self.split)
        os.makedirs(img_dir, exist_ok=True)
        saved = {}
        for r, cs in zip(rows, canv):
            paths, shas = [], []
            for k, c in enumerate(cs):
                bk = _body_key(c)
                if bk in saved:  # 同じ組の中で同じ画像（操作前の 1 枚目など）は 1 枚だけ保存する
                    fn = saved[bk]
                else:
                    fn = f"{r['id']}-{k}.png"
                    c.img.save(os.path.join(img_dir, fn), optimize=True)
                    saved[bk] = fn
                paths.append(publish_path(os.path.join(pub_dir, fn)))
                shas.append(file_sha256(os.path.join(img_dir, fn)))
            r["images"] = paths
            r["image_sha256"] = shas


def _body_key(c):
    body = c.img.crop((0, c.bar_h, c.img.width, c.img.height))
    return "px:" + hashlib.sha256(f"{body.size}".encode() + body.tobytes()).hexdigest()


def index_seed(seed, pair_id) -> int:
    """画像の背景の種（組ごと。両側で同じ）。"""
    return int(_h(f"{VERSION}|{seed}|scene|{pair_id}")[:16], 16)


# ---------------------------------------------------------------- 1 分割・1 ひな形を作る
FONTS_TRAIN = ["ヒラギノ角ゴシック W3.ttc", "ヒラギノ角ゴシック W6.ttc"]
FONTS_HELDOUT = ["ヒラギノ丸ゴ ProN W4.ttc"]


def fonts_for(split, i):
    """eval の奇数番の組だけ、train / dev で使わない書体（screens-v3 と同じ方針）。"""
    return FONTS_HELDOUT if (split == "eval" and i % 2 == 1) else FONTS_TRAIN


def make_template_split(t, split, n_pairs, seed, out_root, published_root, used, blocked, prefix="ls1"):
    """used: 全分割で一意にする content_keys（更新する）、blocked: ほかの分割の family_keys。
    戻り: (rows, この分割の family_keys)"""
    fams = family_split(t)[split]
    if not fams:
        raise RuntimeError(f"{t.name}: {split} の族がない")
    rng = rng_for(seed, split, t.name)
    order = list(fams)
    rng.shuffle(order)
    pb = PairBuilder(t, split, seed, out_root, published_root)
    rows, fam_here = [], set()
    for i in range(n_pairs):
        pair_id = f"{prefix}-{split}-{t.name}-{i:05d}"
        fonts = fonts_for(split, i)
        got = None
        for attempt in range(MAX_ATTEMPTS):
            fam = order[(i + attempt // 8) % len(order)]  # 同じ族で 8 回失敗したら次の族へ
            res = pb.build(rng, fam, pair_id, i, fonts=fonts)
            if res is None:
                continue
            rs, keys, canv = res
            ck = set().union(*(k[0] for k in keys))
            fk = set().union(*(k[1] for k in keys))
            if ck & used or fk & blocked:
                continue
            got = (rs, ck, fk, canv)
            break
        if got is None:
            raise RuntimeError(f"{pair_id}: 重ならない対照ペアを {MAX_ATTEMPTS} 回で作れなかった（語彙を増やすか件数を減らす）")
        rs, ck, fk, canv = got
        pb.pos_counter[len(option_keys_of(rs[0]))] += 1
        pb.save(rs, canv)
        used |= ck
        fam_here |= fk
        rows += rs
    return rows, fam_here


# ---------------------------------------------------------------- 件数
def parse_counts(s):
    """'screen=200,deadline=50' → {domain: 行数}"""
    out = {}
    if not s:
        return out
    for part in s.split(","):
        k, v = part.split("=")
        k = k.strip()
        if k not in DOMAINS:
            raise ValueError(f"分野の名前が違う: {k}（{', '.join(DOMAINS)}）")
        out[k] = int(v)
    return out


def plan_pairs(domains, train_rows: dict, eval_pairs, dev_pairs, templates=None, dev_only_pairs=0, dev_set="v2"):
    """{split: {template: 組数}}。train は分野の行数をひな形に均等に割る（端数は名前順の先頭から）。
    dev_only_pairs: dev 専用のひな形ごとの dev の組数（0 で入れない）。既存のひな形の組数と中身には影響しない。"""
    plan = {s: {} for s in SPLIT_ORDER}
    for d in domains:
        for n in templates_of(d, dev_only=True) if dev_only_pairs > 0 else ():
            if TEMPLATES[n].dev_set == "v3" and dev_set != "v3":
                continue
            if not templates or n in templates:
                plan["dev"][n] = dev_only_pairs
        names = templates_of(d)
        if templates:
            names = [n for n in names if n in templates]
        if not names:
            continue
        pairs = max(0, int(train_rows.get(d, 0)) // 2)
        base, extra = divmod(pairs, len(names))
        for j, n in enumerate(names):
            plan["train"][n] = base + (1 if j < extra else 0)
            plan["eval"][n] = eval_pairs
            plan["dev"][n] = dev_pairs
    return plan


# ---------------------------------------------------------------- 全体を作る
def _nonempty(path):
    return os.path.isdir(path) and bool(os.listdir(path))


def code_sha() -> str:
    """生成に使うコード（このファイル・ひな形・共通レンダラー）の指紋。eval の固定の確認に使う。"""
    h = hashlib.sha256()
    for p in ("jevdistill/synth_core.py", "jevdistill/synth_text.py", "jevdistill/synth_screens.py",
              "jevdistill/synth_devonly_ja.py", "jevdistill/synth_devonly_text.py", "jevdistill/synth_devonly_screens.py", "scripts/make_screen_pairs.py"):
        fp = os.path.join(ROOT, p)
        if os.path.exists(fp):
            h.update(p.encode())
            h.update(open(fp, "rb").read())
    return h.hexdigest()


def generate(stage, published_root, plan, seed):
    """stage に全分割を書く（eval → dev → train。ひな形ごとに独立）。戻り: {split: rows}"""
    by_split = {s: [] for s in SPLIT_ORDER}
    for name in sorted({n for s in plan.values() for n in s}):
        t = TEMPLATES[name]
        used, blocked = set(), set()
        for split in SPLIT_ORDER:
            n = plan[split].get(name, 0)
            if n <= 0:
                continue
            rows, fams = make_template_split(t, split, n, seed, stage, published_root, used, blocked)
            blocked |= fams
            by_split[split] += rows
    for split in SPLIT_ORDER:
        by_split[split].sort(key=lambda r: r["id"])
    return by_split


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def rows_digest(rows, out_root) -> str:
    """行の中身の指紋。画像のパスは出力先からの相対にそろえる（置き場所が違っても同じ eval なら同じ値）。"""
    h = hashlib.sha256()
    out_root = os.path.abspath(out_root)
    for r in sorted(rows, key=lambda r: r["id"]):
        r2 = dict(r)
        if r2.get("images"):
            r2["images"] = [os.path.relpath(resolve(p), out_root) for p in r2["images"]]
        h.update(json.dumps(r2, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def images_digest(rows) -> str:
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["id"]):
        for s in r.get("image_sha256") or ():
            h.update(s.encode())
    return h.hexdigest()


def build_manifest(stage, by_split, plan, seed, args=None, out_root=None):
    man = {
        "version": VERSION, "seed": seed, "code_sha256": code_sha(),
        "label_source": "rule（自作の合成画面・文章とルールの関数から決定。教師モデル・Jev・Gemini Decision は不使用）",
        "target": "生成時は全行 null。rule_soft はラベル平滑化（eps）で、モデルの教師確率ではない",
        "domains_target_rows": TARGET_ROWS, "plan_pairs": plan, "family_share": FAMILY_SHARE,
        "rows": {s: len(v) for s, v in by_split.items()},
        "rows_by_domain": {s: dict(sorted(Counter(r["domain"] for r in v).items())) for s, v in by_split.items()},
        "rows_by_template": {s: dict(sorted(Counter(r["template"] for r in v).items())) for s, v in by_split.items()},
        "families": {s: len({r["family"] for r in v}) for s, v in by_split.items()},
        "jsonl_sha256": {s: file_sha256(os.path.join(stage, f"{s}.jsonl")) for s in by_split},
        "images_sha256": {s: images_digest(v) for s, v in by_split.items()},
        "images": {s: sum(len(set(r.get("images") or ())) for r in v) for s, v in by_split.items()},
        "args": args or {},
    }
    extra = {n: TEMPLATES[n].note for n in sorted({r["template"] for r in by_split.get("dev", [])})
             if n in TEMPLATES and TEMPLATES[n].dev_only}
    if extra:
        man["dev_only"] = {"templates": extra, "rows": sum(r["template"] in extra for r in by_split["dev"])}
    # eval の固定: 行の中身（画像は出力先からの相対パス）と画像のバイト列。置き場所には左右されない
    man["eval_lock"] = {"code_sha256": man["code_sha256"], "seed": seed, "plan": plan["eval"],
                        "rows_sha256": rows_digest(by_split["eval"], out_root or stage),
                        "images_sha256": man["images_sha256"]["eval"]}
    return man


def build_dataset(out_root, plan, seed, *, replace=False, args=None, check=True):
    """隣の作業フォルダに全部を作ってから out_root を差し替える（screens-v3 と同じ。中身のあるフォルダには書かない）。"""
    out_root = os.path.abspath(out_root)
    if os.path.exists(out_root) and not os.path.isdir(out_root):
        raise FileExistsError(f"{out_root} はフォルダではない")
    if _nonempty(out_root) and not replace:
        raise FileExistsError(f"{out_root} には既に中身がある（別の --out か --replace）")
    parent = os.path.dirname(out_root)
    os.makedirs(parent, exist_ok=True)
    stage = tempfile.mkdtemp(prefix=f".{os.path.basename(out_root)}.staging-", dir=parent)
    try:
        by_split = generate(stage, out_root, plan, seed)
        for s, rows in by_split.items():
            write_jsonl(os.path.join(stage, f"{s}.jsonl"), rows)
        man = build_manifest(stage, by_split, plan, seed, args, out_root=out_root)
        if check:
            rep = check_rows(by_split, image_root=stage, published_root=out_root)
            man["checks"] = {"errors": len(rep["errors"]), "warnings": len(rep["warnings"])}
            if rep["errors"]:
                raise RuntimeError(f"検査に失敗: {rep['errors'][:5]}")
            with open(os.path.join(stage, "check_report.json"), "w", encoding="utf-8") as f:
                json.dump(rep, f, ensure_ascii=False, indent=1)
        with open(os.path.join(stage, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(man, f, ensure_ascii=False, indent=1)
        with open(os.path.join(stage, "eval_lock.json"), "w", encoding="utf-8") as f:
            json.dump(man["eval_lock"], f, ensure_ascii=False, indent=1)
        moved = None
        if os.path.isdir(out_root):
            if _nonempty(out_root):
                moved = f"{out_root}.old-{time.strftime('%Y%m%d-%H%M%S')}"
                os.rename(out_root, moved)
            else:
                os.rmdir(out_root)
        os.rename(stage, out_root)
        return by_split, man, moved
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def load_dataset(root):
    out = {}
    for s in SPLIT_ORDER:
        p = os.path.join(root, f"{s}.jsonl")
        if os.path.exists(p):
            out[s] = read_jsonl(p)
    return out


# ---------------------------------------------------------------- 検査
def _local_image(path, image_root, published_root):
    """行のパスを、検査するフォルダ（作業フォルダのこともある）の実ファイルに読み替える。"""
    p = resolve(path)
    if image_root and published_root:
        pr = os.path.abspath(published_root)
        if p.startswith(pr + os.sep):
            return os.path.join(image_root, os.path.relpath(p, pr))
    return p


def check_rows(by_split, image_root=None, published_root=None, shortcut_gain=0.15, min_support=24):
    """重複・正解の整合・族の分離・対照ペア・偏りを調べる。errors が空なら合格。warnings は偏りなどの注意。"""
    errors, warnings = [], []
    load_templates(sorted({r["domain"] for v in by_split.values() for r in v}) or DOMAINS)
    ids = Counter(r["id"] for v in by_split.values() for r in v)
    for k, c in ids.items():
        if c > 1:
            errors.append(f"id の重複: {k}")
    key_owner = {}
    fam_owner = {}
    img_owner = {}
    pairs = defaultdict(list)
    for split, rows in by_split.items():
        for r in rows:
            rid = r["id"]
            t = TEMPLATES.get(r.get("template"))
            if t is None:
                errors.append(f"{rid}: 不明なひな形 {r.get('template')}")
                continue
            if r.get("split") != split:
                errors.append(f"{rid}: split の欄 {r.get('split')} が置き場所 {split} と違う")
            if t.dev_only and split != "dev":
                errors.append(f"{rid}: dev 専用のひな形が {split} にある")
            g = r.get("gold")
            if not isinstance(g, list) or sorted(g) != [0.0] * (len(g) - 1) + [1.0]:
                errors.append(f"{rid}: gold が one-hot でない {g}")
                continue
            if r.get("target") is not None and r.get("label_source") == "rule" and not r.get("target_kind"):
                errors.append(f"{rid}: target（教師確率）が入っているのに出どころ target_kind がない")
            try:
                g2 = gold_vector(t, r)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{rid}: 正解を計算し直せない: {e}")
                continue
            if g2 != g:
                errors.append(f"{rid}: ルールから計算した正解 {g2} と gold {g} が違う")
            keys = option_keys_of(r)
            if len(keys) != len(g):
                errors.append(f"{rid}: 選択肢 {len(keys)} と gold {len(g)} の長さが違う")
            rs = r.get("rule_soft")
            if not rs or len(rs) != len(g) or abs(sum(rs) - 1) > 1e-6 or rs.index(max(rs)) != g.index(1.0):
                errors.append(f"{rid}: rule_soft が gold と整合しない")
            if t.kind == "text":
                if r.get("options") is None or r.get("question") is None:
                    errors.append(f"{rid}: 文字の行に options / question がない")
                if r.get("group_id") != r.get("family"):
                    errors.append(f"{rid}: group_id が族と違う")
            else:
                if not r.get("images") or "q" not in r:
                    errors.append(f"{rid}: 画像の行に images / q がない")
                for p, sha in zip(r.get("images") or (), r.get("image_sha256") or ()):
                    lp = _local_image(p, image_root, published_root)
                    if not os.path.exists(lp):
                        errors.append(f"{rid}: 画像がない {p}")
                    elif file_sha256(lp) != sha:
                        errors.append(f"{rid}: 画像の中身が記録と違う {p}")
                    else:
                        o = img_owner.setdefault(sha, r["pair_id"])
                        if o != r["pair_id"]:
                            errors.append(f"{rid}: 同じ画像が別の組 {o} にもある")
            for k in r.get("content_keys", []):
                o = key_owner.setdefault(k, (split, r["pair_id"]))
                if o[1] != r["pair_id"]:
                    errors.append(f"{rid}: 内容の重複 {k[:20]} が {o[1]} と同じ")
            for k in r.get("family_keys", []):
                o = fam_owner.setdefault(k, split)
                if o != split:
                    errors.append(f"{rid}: 族の鍵 {k[:24]} が {o} と {split} をまたぐ")
            pairs[r["pair_id"]].append(r)
    for pid, rs in pairs.items():
        if len(rs) != 2:
            errors.append(f"{pid}: 組が 2 問でない（{len(rs)}）")
            continue
        a, b = rs
        if a["gold"] == b["gold"]:
            errors.append(f"{pid}: 対照ペアの正解が同じ")
        if a["family"] != b["family"]:
            errors.append(f"{pid}: 組の族が違う")
        if TEMPLATES[a["template"]].kind == "image":
            if a["state"] != b["state"] or a["q"] != b["q"]:
                errors.append(f"{pid}: 画像の組の文字（state / 問い）が違う（文字だけで当てられる）")
            if a.get("image_sha256") == b.get("image_sha256"):
                errors.append(f"{pid}: 画像の組の画像が同じ")
        else:
            if a["question"] != b["question"] or a["options"] != b["options"]:
                errors.append(f"{pid}: 文字の組の問い・選択肢が違う")
    bias = bias_report(by_split, shortcut_gain=shortcut_gain, min_support=min_support)
    warnings += bias["warnings"]
    return {"errors": errors, "warnings": warnings, "bias": bias,
            "n": {s: len(v) for s, v in by_split.items()}, "pairs": len(pairs)}


def _best_map_acc(items):
    """items: [(特徴の値, 正解)]。特徴の値ごとに多数派の正解を当てる決定則の正答率と、多数派だけの正答率。"""
    by = defaultdict(Counter)
    tot = Counter()
    for f, g in items:
        by[f][g] += 1
        tot[g] += 1
    n = len(items)
    if not n:
        return None, None
    acc = sum(c.most_common(1)[0][1] for c in by.values()) / n
    base = tot.most_common(1)[0][1] / n
    return acc, base


TEXT_PROBES = {
    "neg_word": lambda r: any(w in r.get("state", "") for w in ("ない", "不要", "禁止", "除", "取り消")),
    "has_tadashi": lambda r: "ただし" in r.get("state", ""),
}


def bias_report(by_split, shortcut_gain=0.15, min_support=24):
    """正解の位置・true の割合・記録した手がかり（色・位置・問いの向き）と文字の特徴による近道の強さ。"""
    out = {"gold_pos": {}, "noul_true": {}, "shortcuts": [], "pair_longer_state": {}, "warnings": []}
    for split, rows in by_split.items():
        pos = defaultdict(Counter)
        for r in rows:
            if r["type"] == "choice":
                pos[len(r["gold"])][r["gold"].index(1.0)] += 1
        out["gold_pos"][split] = {str(n): dict(sorted(c.items())) for n, c in sorted(pos.items())}
        for n, c in pos.items():
            tot = sum(c.values())
            if tot >= min_support:
                dev = max(abs(c.get(i, 0) / tot - 1 / n) for i in range(n))
                if dev > 0.15:
                    out["warnings"].append(f"{split}: {n} 択の正解位置が偏っている（最大のずれ {dev:.2f}）")
        tr = defaultdict(list)
        for r in rows:
            if r["type"] == "noul":
                tr[r["domain"]].append(r["gold"][0] == 1.0)
        out["noul_true"][split] = {d: round(sum(v) / len(v), 3) for d, v in sorted(tr.items())}
        # 手がかりごとの近道（ひな形ごと）
        by_t = defaultdict(list)
        for r in rows:
            by_t[r["template"]].append(r)
        for name, rs in sorted(by_t.items()):
            feats = sorted({k for r in rs for k in (r.get("cues") or {}) if k != "gold_pos"})
            probes = [(f, (lambda r, f=f: json.dumps((r.get("cues") or {}).get(f), ensure_ascii=False))) for f in feats]
            if rs and "state" in rs[0] and "q" not in rs[0]:
                probes += list(TEXT_PROBES.items())
            probes.append(("answer_position", lambda r: r["gold"].index(1.0)))  # 参考（位置だけで当てる）
            for f, fn in probes:
                items = [(fn(r), r["gold"].index(1.0) if r["type"] == "choice" else r["gold"][0]) for r in rs]
                if f == "answer_position":
                    # 「いつも同じ位置」の決定則の最高の正答率
                    c = Counter(r["gold"].index(1.0) for r in rs)
                    acc, base = c.most_common(1)[0][1] / len(rs), None
                else:
                    acc, base = _best_map_acc(items)
                rec = {"split": split, "template": name, "feature": f, "n": len(rs), "acc": round(acc, 3),
                       "majority": None if base is None else round(base, 3)}
                out["shortcuts"].append(rec)
                if base is not None and len(rs) >= min_support and acc - base > shortcut_gain:
                    out["warnings"].append(f"{split}/{name}: 手がかり {f} だけで {acc:.2f}（多数派 {base:.2f}）当たる")
        # 文字の組: 長い方が正解（true）か
        pairs = defaultdict(list)
        for r in rows:
            if "question" in r and r["type"] == "noul":
                pairs[r["pair_id"]].append(r)
        hits = [max(v, key=lambda x: len(x["state"]))["gold"][0] == 1.0 for v in pairs.values()
                if len(v) == 2 and len(v[0]["state"]) != len(v[1]["state"])]
        if hits:
            out["pair_longer_state"][split] = {"n": len(hits), "longer_is_true": round(sum(hits) / len(hits), 3)}
    return out


# ---------------------------------------------------------------- 既存の評価セットとの重なり
def existing_eval_keys(root=ROOT, heavy=False):
    """既存の評価・dev（screens-v3 eval/dev、ui32、dev-ja、ja15、任意で v2 の val / val_kl / jeval）の鍵。"""
    keys = {"nk": set(), "fam": set(), "img": set(), "sources": []}

    def add_rows(path, tag):
        if not os.path.exists(path):
            return
        keys["sources"].append(tag)
        for r in read_jsonl(path):
            q = r.get("question")
            if q is None and isinstance(r.get("q"), dict):
                q = r["q"].get("instructions", "")
            if not r.get("images"):
                keys["nk"].add(norm_key(r.get("state", ""), q or ""))
            keys["fam"] |= set(r.get("family_keys") or ()) | set(r.get("content_keys") or ())
            for p in r.get("images") or ():
                fp = resolve(p)
                if os.path.exists(fp):
                    keys["img"].add(file_sha256(fp))

    for p in ("data/screens-v3/eval.jsonl", "data/screens-v3/dev.jsonl", "data/ui32/eval.jsonl", "data/dev-ja/dev_ja.jsonl"):
        add_rows(os.path.join(root, p), p)
    if heavy:
        for p in ("data/v2/val.jsonl", "data/v2/val_kl.jsonl", "data/v2/jeval.jsonl"):
            add_rows(os.path.join(root, p), p)
    try:
        import sys
        sys.path.insert(0, os.path.join(root, "scripts"))
        from http_bench import JA_ITEMS  # noqa: E402
        for _n, st, q, _g in JA_ITEMS:
            keys["nk"].add(norm_key(st, q.get("instructions", "")))
        keys["sources"].append("ja15")
    except Exception:  # noqa: BLE001
        pass
    return keys


def overlap_existing(by_split, keys, image_root=None, published_root=None):
    bad = []
    for split, rows in by_split.items():
        for r in rows:
            q = r.get("question") if "question" in r else r["q"].get("instructions", "")
            if not r.get("images") and norm_key(r.get("state", ""), q) in keys["nk"]:
                bad.append({"id": r["id"], "kind": "text"})
            if set(r.get("family_keys", [])) & keys["fam"] or set(r.get("content_keys", [])) & keys["fam"]:
                bad.append({"id": r["id"], "kind": "family"})
            for s in r.get("image_sha256") or ():
                if s in keys["img"]:
                    bad.append({"id": r["id"], "kind": "image"})
    return bad
