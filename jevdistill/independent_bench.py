"""独立最終評価ベンチ（independent-bench, ib-v1）の中核。生成・固定（manifest）・検査・採点・退行判定。mlx も torch も import しない。

位置づけ
  学習教材（data/v2, lora-synth, screens-v*）とは別に、ひな形・文面・描画をゼロから書いた「最終評価だけ」に使う難問集。
  学習・dev・best 選び・候補の選抜・類題づくりには使わない（INDEPENDENT_BENCH.md）。この方針を守るため:
    - 行の split は常に "final_eval_only"、target（教師確率）は常に null。教師モデルの出力は使わない（正解はルール）。
    - 採点は集計だけを出し、誤答の行の文面・類題の種は書き出さない（--list-ids を付けたときだけ id を出す）。
    - 採点のたびに台帳（results/independent-bench/ledger.jsonl）へ予測ファイルの sha256 を記録し、同じ版で
      採点した候補の数が上限（既定 3）を超えると止める（候補の選抜に繰り返し使うことを防ぐ）。
    - check は、学習側のファイル（data/ の他の jsonl・画像）にベンチの行や画像が入り込んでいないか、
      学習・評価のスクリプトがベンチのパスを参照していないかも調べる。

行の形式（既存の H2O の経路がそのまま読む）
  文字: id, type(noul|choice), state, question, options（noul は ["true","false"]）, option_keys（choice）,
        option_texts（noul の説明）, gold（options の順）, target=null, source="independent_bench"
  画像: id, images（ROOT からの相対）, state, q（shim の問い）, type, gold（q の criteria の順）,
        font, heldout_template=true（h2o_eval.summarize_images の区分がそのまま使える）
  共通: pair_id, bench, split, domain, template, family, kind, answer, rationale（正解の根拠）, facts（正解を決める値）,
        pivot（組で変えた 1 か所）, tags, eval_tags, cues（偏り検査用の記録）

対照ペア: 1 組 2 問。判定に効く 1 か所（pivot）だけを変えて正解を変える。choice は 2 問で選択肢の並びが同じ、
noul は組で true / false が 1 問ずつ。画像の組は state と問いが完全に同じで画像だけが違う。
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERSION = "ib-v1"
SOURCE = "independent_bench"
SPLIT = "final_eval_only"
DEFAULT_SEED = 7_310_2027
DEFAULT_OUT = os.path.join(ROOT, "data", "independent-bench", "v1")
LEDGER = os.path.join(ROOT, "results", "independent-bench", "ledger.jsonl")
DOMAINS = ("business", "numeric", "safety", "screen", "action", "state")
DOMAIN_JA = {"business": "業務判断", "numeric": "数値", "safety": "安全", "screen": "画面認識",
             "action": "操作", "state": "状態変化"}
CODE_FILES = ("jevdistill/independent_bench.py", "jevdistill/independent_bench_text.py",
              "jevdistill/independent_bench_draw.py")
OVERCONF = 0.8
DHASH_NEAR = 12

REGISTRY: dict = {}


# ---------------------------------------------------------------- ひな形
class Tmpl:
    """ひな形の基底。sample が組の 2 つの facts を返し、truth が正解の鍵（choice は正準の鍵、noul は bool）を返す。

    文字: render(f) -> (state, question)、noul_desc(f) -> (true の説明, false の説明)
    画像: prompt(f) -> (state, instructions)、draw(f, style) -> [PIL.Image, ...]、noul_desc(f)
    choice: options(f) -> [(正準の鍵, 表示名, 説明), ...]（組の 2 問で同じ）
    """

    name = domain = kind = qtype = None
    pairs = 0

    def sample(self, rng, k):
        raise NotImplementedError

    def truth(self, f):
        raise NotImplementedError

    def options(self, f):
        return []

    def noul_desc(self, f):
        return ("はい", "いいえ")

    def why(self, f):
        raise NotImplementedError

    def tags(self, f):
        return []

    def family(self, f):
        return self.name

    def cues(self, f):
        return {}

    def core(self, f):
        """組を区別する中身。これが同じ組を 2 つ作らない（名前だけ違う焼き直しを防ぐ）。None なら本文の一致だけを見る。"""
        return None


def register(cls):
    t = cls()
    assert t.name not in REGISTRY, t.name
    assert t.domain in DOMAINS and t.kind in ("text", "image") and t.qtype in ("noul", "choice"), t.name
    REGISTRY[t.name] = t
    return cls


def load_templates():
    importlib.import_module("jevdistill.independent_bench_text")
    importlib.import_module("jevdistill.independent_bench_draw")
    return dict(sorted(REGISTRY.items(), key=lambda kv: (DOMAINS.index(kv[1].domain), kv[0])))


def rng_for(seed, *parts) -> random.Random:
    h = hashlib.sha256("|".join([str(seed), *map(str, parts)]).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def code_sha() -> str:
    h = hashlib.sha256()
    for p in CODE_FILES:
        with open(os.path.join(ROOT, p), "rb") as fh:
            h.update(p.encode() + b"\0" + fh.read() + b"\0")
    return h.hexdigest()


_KEEP = re.compile(r"[^\w]+", re.UNICODE)


def norm(s) -> str:
    return _KEEP.sub("", str(s or "")).replace("_", "").lower()


def image_key(name, f) -> str:
    """画像の中身の鍵。問いの向き（polarity）と内部の値は除く。"""
    return name + "|" + canon({k: v for k, v in f.items() if not k.startswith("_") and k not in ("polarity", "pivot")})


def text_of(row) -> tuple:
    """(state, question, 選択肢の説明の並び)。画像の行は q から。"""
    if "q" in row:
        q = row["q"]
        crit = q.get("criteria") or {}
        opts = list(crit.values()) if isinstance(crit, dict) else list(crit)
        return row.get("state", ""), q.get("instructions", ""), opts
    return row.get("state", ""), row.get("question", ""), list(row.get("option_texts") or row.get("options") or [])


# ---------------------------------------------------------------- 行づくり
def _position_plan(rng, n_opts, n_pairs):
    """choice の組ごとの (A の正解位置, B の正解位置)。順序つきの全組を回して均等にする。"""
    allp = [(i, j) for i in range(n_opts) for j in range(n_opts) if i != j]
    rng.shuffle(allp)
    return [allp[k % len(allp)] for k in range(n_pairs)]


def _order_options(rng, opts, ka, kb, pa, pb):
    keys = [o[0] for o in opts]
    rest = [k for k in keys if k not in (ka, kb)]
    rng.shuffle(rest)
    order = [None] * len(keys)
    order[pa], order[pb] = ka, kb
    it = iter(rest)
    return [k if k is not None else next(it) for k in order]


def build_rows(t: Tmpl, seed, img_dir=None, published_img_dir=None, used=None):
    """ひな形 1 つ分の行（2 × pairs）。画像はここで描いて img_dir に保存する（published_img_dir は行に書くパスの元）。"""
    rng = rng_for(seed, VERSION, t.name)
    used = used if used is not None else set()
    rows = []
    plan = None
    for k in range(t.pairs):
        for attempt in range(400):
            fa, fb = t.sample(rng, k)
            ta, tb = t.truth(fa), t.truth(fb)
            if ta == tb:
                continue
            if t.kind == "text":
                # 問いの向き（polarity）だけを裏返した組も重複とみなすので、問いは鍵に入れない
                keys = [norm(t.render(f)[0]) for f in (fa, fb)]
            else:
                keys = [image_key(t.name, f) for f in (fa, fb)]
            if keys[0] == keys[1] or keys[0] in used or keys[1] in used:
                continue
            core = t.core(fa)
            if core is not None:
                ck = "core|" + t.name + "|" + canon(core)
                if ck in used:
                    continue
                used.add(ck)
            used.update(keys)
            break
        else:
            raise RuntimeError(f"{t.name}: 組 {k} の重ならない facts が作れない")
        pair_id = f"ib1-{t.name}-{k:03d}"
        if t.qtype == "choice":
            opts = t.options(fa)
            assert [o[:3] for o in opts] == [o[:3] for o in t.options(fb)], f"{t.name}: 組で選択肢が違う"
            if plan is None:
                plan = _position_plan(rng, len(opts), t.pairs)
            pa, pb = plan[k]
            order = _order_options(rng, opts, ta, tb, pa, pb)
        else:
            order = None
        style = {"pair": k, "seed": rng.randrange(1 << 30)} if t.kind == "image" else None
        swap = rng.random() < 0.5
        for idx, (f, which) in enumerate(((fb, "b"), (fa, "a")) if swap else ((fa, "a"), (fb, "b"))):
            f = dict(f)
            f["_order"] = order
            if style is not None:
                f["_style"] = dict(style)
            row = make_row(t, f, pair_id, f"{pair_id}-{idx}", which, img_dir, published_img_dir)
            rows.append(row)
    return rows


def _gold_choice(order, key):
    return [1.0 if k == key else 0.0 for k in order]


def make_row(t: Tmpl, f, pair_id, rid, which, img_dir=None, published_img_dir=None):
    ans = t.truth(f)
    row = {"id": rid, "pair_id": pair_id, "bench": VERSION, "source": SOURCE, "split": SPLIT,
           "domain": t.domain, "template": t.name, "family": f"ib1:{t.family(f)}", "kind": t.kind, "type": t.qtype}
    if t.qtype == "choice":
        opts = {o[0]: o for o in t.options(f)}
        order = f["_order"]
        names = [opts[k][1] for k in order]
        descs = [opts[k][2] for k in order]
        gold = _gold_choice(order, ans)
        answer = opts[ans][1]
    else:
        names = descs = None
        gold = [1.0, 0.0] if ans else [0.0, 1.0]
        answer = "true" if ans else "false"
    if t.kind == "text":
        state, question = t.render(f)
        row.update({"state": state, "question": question})
        if t.qtype == "choice":
            row.update({"options": descs, "option_keys": names})
        else:
            td, fd = t.noul_desc(f)
            row.update({"options": ["true", "false"], "option_texts": [f"true: {td}", f"false: {fd}"]})
        row.update({"gold": gold, "target": None})
    else:
        state, instr = t.prompt(f)
        if t.qtype == "choice":
            crit = dict(zip(names, descs))
        else:
            td, fd = t.noul_desc(f)
            crit = {"true": td, "false": fd}
        row.update({"state": state, "q": {"type": t.qtype, "instructions": instr, "criteria": crit}, "gold": gold,
                    "target": None, "heldout_template": True})
        if img_dir is not None:
            from .independent_bench_draw import FONTSETS, render_images

            ims, meta = render_images(t, f)
            files, shas, paths = [], [], []
            for n, im in enumerate(ims):
                fn = f"{rid}-{n}.png"
                fp = os.path.join(img_dir, fn)
                im.save(fp, format="PNG", optimize=False, compress_level=6)
                files.append(f"img/{fn}")
                shas.append(file_sha256(fp))
                paths.append(os.path.join(published_img_dir, fn) if published_img_dir else fp)
            row.update({"images": paths, "image_files": files, "image_sha256": shas,
                        "font": f"ib_eval_fonts:{meta['fontset']}", "layout": meta})
            assert meta["fontset"] in FONTSETS
    row.update({"answer": answer, "rationale": t.why(f), "facts": {k: v for k, v in f.items() if not k.startswith("_")},
                "order": f.get("_order"), "style": f.get("_style"), "pivot": f.get("pivot"),
                "tags": sorted(set(t.tags(f))), "cues": t.cues(f), "pair_role": which})
    row["eval_tags"] = [x for x in row["tags"] if x in ("small_text", "digits", "similar_buttons", "position_swap",
                                                        "anonymous_ui")]
    return row


# ---------------------------------------------------------------- 生成と固定
def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def row_sha(row) -> str:
    """行の中身の sha256。画像のパスは置き場所で変わるので除き、画像はバイト列の sha256（image_sha256）で縛る。"""
    return sha256_bytes(canon({k: v for k, v in row.items() if k != "images"}).encode())


def _published(out_dir):
    out_abs = os.path.abspath(out_dir)
    rel = os.path.relpath(out_abs, ROOT)
    return rel if not rel.startswith("..") else out_abs


def generate(out_dir, seed=DEFAULT_SEED, replace=False, templates=None, log=print):
    """全ひな形の行と画像を作り、隣の作業フォルダで完成させてから out_dir に置く。中身があれば止まる（replace で旧版を退避）。"""
    out_dir = os.path.abspath(out_dir)
    if os.path.exists(out_dir) and os.listdir(out_dir) and not replace:
        raise SystemExit(f"{out_dir} に中身がある（固定版は上書きしない。作り直すなら --replace、旧版は退避される）")
    stage = f"{out_dir}.staging-{os.getpid()}"
    if os.path.exists(stage):
        shutil.rmtree(stage)
    os.makedirs(os.path.join(stage, "img"))
    published_img = os.path.join(_published(out_dir), "img")
    t0 = time.time()
    rows = []
    used = set()
    for name, t in (templates or load_templates()).items():
        t1 = time.time()
        rows += build_rows(t, seed, os.path.join(stage, "img") if t.kind == "image" else None, published_img, used)
        log(f"  {name}: {2 * t.pairs} 行 {time.time() - t1:.1f}s")
    write_jsonl(os.path.join(stage, "eval.jsonl"), rows)
    man = build_manifest(rows, seed)
    with open(os.path.join(stage, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(stage, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write("独立最終評価ベンチ（ib-v1）。最終評価専用。学習・dev・best 選び・候補選抜・類題づくりに使わない。\n"
                 "手順と方針はリポジトリ直下の INDEPENDENT_BENCH.md。中身は書き換えない（manifest.json で検証される）。\n")
    if os.path.exists(out_dir):
        if os.listdir(out_dir):
            old = f"{out_dir}.old-{time.strftime('%Y%m%d-%H%M%S')}"
            _chmod_tree(out_dir, writable=True)
            os.rename(out_dir, old)
            log(f"  旧版を {old} に退避")
        else:
            os.rmdir(out_dir)
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    os.rename(stage, out_dir)
    _chmod_tree(out_dir, writable=False)
    log(f"  {len(rows)} 行、{sum(len(r.get('image_files') or ()) for r in rows)} 枚、{time.time() - t0:.1f}s")
    return rows, man


def _chmod_tree(path, writable):
    for dp, dns, fns in os.walk(path):
        for fn in fns:
            os.chmod(os.path.join(dp, fn), 0o644 if writable else 0o444)


def build_manifest(rows, seed):
    by_dom = Counter(r["domain"] for r in rows)
    by_t = Counter(r["template"] for r in rows)
    imgs = {f: s for r in rows for f, s in zip(r.get("image_files") or (), r.get("image_sha256") or ())}
    man = {
        "bench": VERSION, "usage": "final_eval_only", "seed": seed, "code_sha256": code_sha(),
        "rows": len(rows), "pairs": len({r["pair_id"] for r in rows}), "images": len(imgs),
        "by_domain": dict(sorted(by_dom.items())), "by_template": dict(sorted(by_t.items())),
        "by_kind": dict(sorted(Counter(r["kind"] for r in rows).items())),
        "by_type": dict(sorted(Counter(r["type"] for r in rows).items())),
        "row_sha256": {r["id"]: row_sha(r) for r in rows},
        "image_sha256": dict(sorted(imgs.items())),
        "python": sys.version.split()[0],
    }
    try:
        import PIL

        man["pillow"] = PIL.__version__
    except Exception:  # noqa: BLE001
        man["pillow"] = None
    man["fonts_sha256"] = _font_shas() if imgs else {}
    man["rows_digest"] = sha256_bytes(canon(man["row_sha256"]).encode())
    man["images_digest"] = sha256_bytes(canon(man["image_sha256"]).encode())
    man["digest"] = sha256_bytes((man["rows_digest"] + man["images_digest"]).encode())
    return man


def _font_shas():
    """描画に使った書体の sha256（OS の更新で書体が変わると描き直しが一致しなくなるため、原因を追えるように残す）。"""
    from .independent_bench_draw import FONT_DIR, FONTSETS

    return {f: file_sha256(os.path.join(FONT_DIR, f)) for f in sorted({x for fs in FONTSETS.values() for x in fs})}


def load_bench(bench_dir=DEFAULT_OUT):
    rows = read_jsonl(os.path.join(bench_dir, "eval.jsonl"))
    with open(os.path.join(bench_dir, "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    return rows, man


def verify_manifest(bench_dir, rows=None, man=None, expect_digest=None):
    """行・画像を manifest と突き合わせる。誤りの一覧を返す（空なら一致）。"""
    if rows is None or man is None:
        rows, man = load_bench(bench_dir)
    errs = []
    if man.get("bench") != VERSION:
        errs.append(f"版が違う: {man.get('bench')} != {VERSION}")
    rs = man.get("row_sha256") or {}
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        errs.append("行の id が重複")
    if set(ids) != set(rs):
        errs.append(f"行の集合が manifest と違う（manifest に無い {len(set(ids) - set(rs))}、欠け {len(set(rs) - set(ids))}）")
    for r in rows:
        if rs.get(r["id"]) not in (None, row_sha(r)):
            errs.append(f"{r['id']}: 行の中身が manifest と違う")
    for f, s in (man.get("image_sha256") or {}).items():
        fp = os.path.join(bench_dir, f)
        if not os.path.exists(fp):
            errs.append(f"{f}: 画像が無い")
        elif file_sha256(fp) != s:
            errs.append(f"{f}: 画像が manifest と違う")
    for r in rows:
        for f, s in zip(r.get("image_files") or (), r.get("image_sha256") or ()):
            if (man.get("image_sha256") or {}).get(f) != s:
                errs.append(f"{r['id']}: 画像 {f} の sha256 が manifest と違う")
    # 行のダイジェストは画像のパス（images）を含まないので、パスの先が同じ画像かを別に確かめる
    for r in rows:
        for p, s in zip(r.get("images") or (), r.get("image_sha256") or ()):
            fp = p if os.path.isabs(p) else os.path.join(ROOT, p)
            if not os.path.exists(fp) or file_sha256(fp) != s:
                errs.append(f"{r['id']}: images のパス {p} の画像が manifest と違うか無い")
        if len(r.get("images") or ()) != len(r.get("image_sha256") or ()):
            errs.append(f"{r['id']}: images と image_sha256 の数が違う")
    img_dir = os.path.join(bench_dir, "img")
    extra = {f"img/{x}" for x in (os.listdir(img_dir) if os.path.isdir(img_dir) else ())} - set(man.get("image_sha256") or {})
    if extra:
        errs.append(f"manifest に無い画像がある: {sorted(extra)[:5]}")
    d = sha256_bytes(canon(rs).encode())
    if d != man.get("rows_digest"):
        errs.append("rows_digest が合わない")
    di = sha256_bytes(canon(man.get("image_sha256") or {}).encode())
    if di != man.get("images_digest"):
        errs.append("images_digest が合わない")
    if sha256_bytes((d + di).encode()) != man.get("digest"):
        errs.append("digest が合わない")
    if expect_digest and man.get("digest") != expect_digest:
        errs.append(f"digest が固定値と違う: {man.get('digest')} != {expect_digest}")
    return errs


# ---------------------------------------------------------------- 検査
def check_rows(rows, bench_dir=None, rerender_images=False):
    """正解の再計算・文面の再現・形式・対照・重複。戻り: (errors, warnings, stats)。"""
    tm = load_templates()
    errs, warns = [], []
    by_pair = defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)
        t = tm.get(r["template"])
        if t is None:
            errs.append(f"{r['id']}: 未知のひな形 {r['template']}")
            continue
        f = dict(r["facts"])
        f["_order"] = r.get("order")
        if r.get("style") is not None:
            f["_style"] = r["style"]
        # 正解をルールから計算し直す
        ans = t.truth(f)
        if r["type"] == "choice":
            names = {o[0]: o[1] for o in t.options(f)}
            gold = _gold_choice(r["order"], ans)
            exp_answer = names.get(ans)
        else:
            gold = [1.0, 0.0] if ans else [0.0, 1.0]
            exp_answer = "true" if ans else "false"
        if gold != r["gold"] or exp_answer != r["answer"]:
            errs.append(f"{r['id']}: gold がルールの正解と違う")
        if r.get("target") is not None:
            errs.append(f"{r['id']}: target が null でない（最終評価では教師確率を持たない）")
        if r.get("split") != SPLIT or r.get("source") != SOURCE:
            errs.append(f"{r['id']}: split / source が最終評価専用になっていない")
        if abs(sum(r["gold"]) - 1.0) > 1e-9 or sorted(r["gold"])[-1] != 1.0:
            errs.append(f"{r['id']}: gold が one-hot でない")
        # 文面を facts から作り直して一致を確かめる（行の文面と正解の根拠が同じ facts から来ていること）
        re_row = make_row(t, f, r["pair_id"], r["id"], r.get("pair_role"))
        for k in ("state", "question", "options", "option_keys", "option_texts", "q", "rationale"):
            if k in r and r.get(k) != re_row.get(k):
                errs.append(f"{r['id']}: {k} が facts から作り直したものと違う")
        if not r.get("rationale"):
            errs.append(f"{r['id']}: 正解の根拠が空")
        if r["kind"] == "image":
            if not r.get("images") or len(r["images"]) != len(r.get("image_sha256") or ()):
                errs.append(f"{r['id']}: 画像の記録が足りない")
            if bench_dir:
                for fn, s in zip(r.get("image_files") or (), r.get("image_sha256") or ()):
                    fp = os.path.join(bench_dir, fn)
                    if not os.path.exists(fp) or file_sha256(fp) != s:
                        errs.append(f"{r['id']}: 画像 {fn} が無いか sha256 が違う")
    if rerender_images:
        errs += rerender_check(rows, bench_dir)
    # 対照ペア
    n_pairs = 0
    for pid, ps in by_pair.items():
        if len(ps) != 2:
            errs.append(f"{pid}: 組が 2 問でない（{len(ps)}）")
            continue
        n_pairs += 1
        a, b = ps
        if a["gold"] == b["gold"]:
            errs.append(f"{pid}: 組の 2 問で正解が同じ")
        if a["type"] != b["type"] or a["template"] != b["template"]:
            errs.append(f"{pid}: 組の型・ひな形が違う")
        if a["type"] == "choice" and (a.get("option_keys"), a.get("options"), (a.get("q") or {}).get("criteria")) != \
                (b.get("option_keys"), b.get("options"), (b.get("q") or {}).get("criteria")):
            errs.append(f"{pid}: 組で選択肢が違う")
        sa, qa, oa = text_of(a)
        sb, qb, ob = text_of(b)
        if a["kind"] == "image":
            if (sa, qa, oa) != (sb, qb, ob):
                errs.append(f"{pid}: 画像の組で文字（state・問い・選択肢）が違う（文字だけで当てられる）")
            if a.get("image_sha256") == b.get("image_sha256"):
                errs.append(f"{pid}: 画像の組で画像が同じ")
        else:
            if qa != qb or oa != ob:
                errs.append(f"{pid}: 文字の組で問いか選択肢が違う")
            if sa == sb:
                errs.append(f"{pid}: 文字の組で本文が同じ")
            ratio = _edit_ratio(sa, sb)
            if ratio > 0.6:
                warns.append(f"{pid}: 組の本文の差が大きい（{ratio:.2f}）")
    # 重複
    seen_text, seen_img = {}, {}
    seen_body = {}
    for r in rows:
        s, q, o = text_of(r)
        body = norm(s) if r["kind"] == "text" else image_key(r["template"], r["facts"])
        if body in seen_body:
            errs.append(f"{r['id']}: 本文（画像は中身）が {seen_body[body]} と同じ（問いの向きだけ違う重複も含む）")
        seen_body.setdefault(body, r["id"])
        key = norm(s) + "|" + norm(q) + "|" + norm("".join(o))
        if r["kind"] == "text":
            if key in seen_text:
                errs.append(f"{r['id']}: 文字の問いが {seen_text[key]} と重複")
            seen_text.setdefault(key, r["id"])
        for n, sha in enumerate(r.get("image_sha256") or ()):
            # 状態変化の組は「操作の前」の 1 枚目を共有する（同じ組・同じ位置だけ許す）
            prev = seen_img.get(sha)
            if prev is not None and prev != (r["pair_id"], n):
                errs.append(f"{r['id']}: 画像 {n} が別の組か別の位置の画像と重複")
            seen_img.setdefault(sha, (r["pair_id"], n))
    stats = {"rows": len(rows), "pairs": n_pairs, "images": len(seen_img),
             "by_domain": dict(sorted(Counter(r["domain"] for r in rows).items())),
             "by_template": dict(sorted(Counter(r["template"] for r in rows).items())),
             "by_tag": dict(sorted(Counter(t for r in rows for t in r.get("tags") or ()).items()))}
    return errs, warns, stats


def rerender_check(rows, bench_dir):
    """画像を facts から描き直し、保存済みのバイト列と一致するか（描画が facts だけで決まること）。"""
    from .independent_bench_draw import render_images
    import io

    tm = load_templates()
    errs = []
    for r in rows:
        if r["kind"] != "image":
            continue
        t = tm[r["template"]]
        f = dict(r["facts"], _order=r.get("order"), _style=r.get("style"))
        ims, _ = render_images(t, f)
        for im, s in zip(ims, r["image_sha256"]):
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=False, compress_level=6)
            if sha256_bytes(buf.getvalue()) != s:
                errs.append(f"{r['id']}: 描き直した画像が保存済みと違う")
    return errs


def _edit_ratio(a, b):
    """2 つの本文の違いの割合（共通の先頭・末尾を除いた残りの長さ / 長い方の長さ）。"""
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a), len(b)) - i and a[-1 - j] == b[-1 - j]:
        j += 1
    return max(len(a), len(b)) and (max(len(a), len(b)) - i - j) / max(len(a), len(b))


# ---------------------------------------------------------------- 偏り
NEG_WORDS = ("ない", "不要", "除", "無し", "ナシ", "なし", "不可", "できません", "ません")


def bias_report(rows, gain=0.10, min_n=40):
    """正解の位置・true の割合・単純な決定則（近道）の正答率と、組の両問正解率。"""
    out = {"warnings": []}
    pos = defaultdict(Counter)
    for r in rows:
        if r["type"] == "choice":
            pos[len(r["gold"])][r["gold"].index(1.0)] += 1
    out["choice_gold_position"] = {str(n): dict(sorted(c.items())) for n, c in sorted(pos.items())}
    for n, c in pos.items():
        tot = sum(c.values())
        if tot and max(c.values()) / tot - 1 / n > 0.08:
            out["warnings"].append(f"選択肢 {n} 個の正解位置が偏っている: {dict(c)}")
    by_t = defaultdict(Counter)
    for r in rows:
        if r["type"] == "choice":
            by_t[r["template"]][r["gold"].index(1.0)] += 1
    out["choice_gold_position_by_template"] = {k: dict(sorted(v.items())) for k, v in sorted(by_t.items())}
    noul = [r for r in rows if r["type"] == "noul"]
    out["noul_true_rate"] = round(sum(r["gold"][0] for r in noul) / len(noul), 4) if noul else None
    out["pair_role_a_true"] = None
    # 行の id の末尾（-0 / -1）と正解の相関
    suf = [r for r in noul]
    if suf:
        out["noul_true_rate_by_suffix"] = {s: round(sum(r["gold"][0] for r in suf if r["id"].endswith(s)) /
                                                    max(1, sum(1 for r in suf if r["id"].endswith(s))), 4)
                                           for s in ("-0", "-1")}
    rules = shortcut_rules()
    res = {}
    for name, (applies, pred) in rules.items():
        rs = [r for r in rows if applies(r)]
        if not rs:
            continue
        ok = [_hit(pred(r), r) for r in rs]
        acc = sum(ok) / len(rs)
        pairs = defaultdict(list)
        for r, o in zip(rs, ok):
            pairs[r["pair_id"]].append(o)
        full = [v for v in pairs.values() if len(v) == 2]
        pacc = sum(all(v) for v in full) / len(full) if full else None
        base = _chance(rs)
        res[name] = {"n": len(rs), "acc": round(acc, 4), "chance": round(base, 4),
                     "pair_acc": None if pacc is None else round(pacc, 4)}
        if len(rs) >= min_n and (acc - base > gain or (pacc or 0) > 0.10):
            out["warnings"].append(f"近道 {name} が当たりすぎ: acc {acc:.3f}（偶然 {base:.3f}）、両問正解 {pacc}")
    out["shortcuts"] = res
    # 画像の答えの物理的な位置（記録した cues.answer_pos）
    ap = defaultdict(Counter)
    for r in rows:
        p = (r.get("cues") or {}).get("answer_pos")
        if p is not None:
            ap[r["template"]][str(p)] += 1
    out["answer_screen_position_by_template"] = {k: dict(sorted(v.items())) for k, v in sorted(ap.items())}
    for k, v in ap.items():
        tot = sum(v.values())
        if tot >= 20 and max(v.values()) / tot - 1 / len(v) > 0.15:
            out["warnings"].append(f"{k}: 画面上の正解の位置が偏っている {dict(v)}")
    # 色などの手がかり（cues の bool / 文字列）と正解の一致
    cue_res = {}
    for r in rows:
        for k, v in (r.get("cues") or {}).items():
            if k == "answer_pos" or not isinstance(v, (bool, str)):
                continue
            cue_res.setdefault((r["template"], k), []).append((str(v), _ans(r)))
    cue_out = {}
    for (tn, k), items in cue_res.items():
        acc = _best_map(items)
        maj = Counter(a for _, a in items).most_common(1)[0][1] / len(items)
        cue_out[f"{tn}:{k}"] = {"n": len(items), "best_map_acc": round(acc, 4), "majority": round(maj, 4)}
        if len(items) >= 24 and acc - maj > 0.15:
            out["warnings"].append(f"手がかり {tn}:{k} で正解が当たりすぎ（{acc:.3f} / 多数派 {maj:.3f}）")
    out["cues"] = dict(sorted(cue_out.items()))
    # 一度も正解にならない選択肢（引っかけ）。これを消去すると、実質の偶然の正答率は 1/(選択肢数 - 引っかけ数) になる
    dead = {}
    for tn in sorted({r["template"] for r in rows if r["type"] == "choice"}):
        rs = [r for r in rows if r["template"] == tn]
        names = Counter()
        golds = Counter()
        for r in rs:
            ks = list(r.get("option_keys") or (r.get("q") or {}).get("criteria", {}).keys())
            names.update(set(ks))
            golds[ks[r["gold"].index(1.0)]] += 1
        never = sorted(k for k in names if golds[k] == 0)
        dead[tn] = {"options": len(names), "never_correct": len(never),
                    "effective_chance": round(sum(1 / max(1, len(r["gold"]) - sum(
                        1 for k in (r.get("option_keys") or (r.get("q") or {}).get("criteria", {}).keys()) if k in never))
                        for r in rs) / len(rs), 4)}
    out["never_correct_options"] = dead
    out["lexical_probe"] = lexical_probe(rows)
    for tn, v in out["lexical_probe"].items():
        if max(v["acc"], v["content_acc"]) > 0.75:
            out["warnings"].append(f"{tn}: 表層の語だけで当たりやすい {v}")
    out["giveaway_gram"] = giveaway_grams(rows)
    for tn, v in out["giveaway_gram"].items():
        if v["pairs"] >= 10 and v["rate"] > 0.6:
            out["warnings"].append(f"{tn}: 語「{v['gram']}」の有無だけで {v['hit']}/{v['pairs']} 組が解ける")
    maj = {}
    for r in rows:
        if r["type"] == "choice" and r.get("order"):
            maj.setdefault(r["template"], Counter())[r["order"][r["gold"].index(1.0)]] += 1
    out["choice_majority_answer"] = {k: {"answer": v.most_common(1)[0][0], "acc": round(v.most_common(1)[0][1] / sum(v.values()), 4)}
                                     for k, v in sorted(maj.items())}
    return out


def _ans(r):
    return r["gold"].index(1.0) if r["type"] == "choice" else int(r["gold"][0] == 1.0)


def _best_map(items):
    by = defaultdict(Counter)
    for v, a in items:
        by[v][a] += 1
    return sum(c.most_common(1)[0][1] for c in by.values()) / len(items)


def _chance(rs):
    return sum(1 / len(r["gold"]) for r in rs) / len(rs)


def _hit(i, r):
    return i is not None and r["gold"][i] == 1.0


def shortcut_rules():
    def opts(r):
        return text_of(r)[2]

    def longest(r):
        o = opts(r)
        m = max(len(x) for x in o)
        c = [i for i, x in enumerate(o) if len(x) == m]
        return c[0] if len(c) == 1 else None

    def shortest(r):
        o = opts(r)
        m = min(len(x) for x in o)
        c = [i for i, x in enumerate(o) if len(x) == m]
        return c[0] if len(c) == 1 else None

    def kw(word):
        def f(r):
            c = [i for i, x in enumerate(opts(r)) if word in x]
            return c[0] if len(c) == 1 else None
        return f

    def overlap(r):
        s, q, o = text_of(r)
        ctx = set(s + q)
        sc = [len(set(x) & ctx) / max(1, len(set(x))) for x in o]
        m = max(sc)
        c = [i for i, x in enumerate(sc) if x == m]
        return c[0] if len(c) == 1 else None

    def neg_false(r):
        s = text_of(r)[0]
        return 1 if any(w in s for w in NEG_WORDS) else 0

    def tadashi_false(r):
        return 1 if "ただし" in text_of(r)[0] else 0

    is_choice = lambda r: r["type"] == "choice"  # noqa: E731
    is_noul = lambda r: r["type"] == "noul"  # noqa: E731
    is_text_noul = lambda r: r["type"] == "noul" and r["kind"] == "text"  # noqa: E731
    return {
        "always_first": (lambda r: True, lambda r: 0),
        "always_last": (lambda r: True, lambda r: len(r["gold"]) - 1),
        "always_true": (is_noul, lambda r: 0),
        "always_false": (is_noul, lambda r: 1),
        "longest_option": (is_choice, longest),
        "shortest_option": (is_choice, shortest),
        "option_has_確認": (is_choice, kw("確認")),
        "option_has_報告": (is_choice, kw("報告")),
        "option_has_待": (is_choice, kw("待")),
        "option_most_overlap": (is_choice, overlap),
        "negation_word_means_false": (is_text_noul, neg_false),
        "tadashi_means_false": (is_text_noul, tadashi_false),
    }


def lexical_probe(rows, folds=5):
    """文字の noul の行で、文字 2-gram の素朴ベイズを組単位の交差検証で当てさせる（ひな形ごと）。

    組の 2 問は同じ折に入れる。高すぎるひな形は、表層の語だけで答えが決まりやすい（言い換えの幅が狭い）しるし。"""
    out = {}
    by_t = defaultdict(list)
    for r in rows:
        if r["type"] == "noul" and r["kind"] == "text":
            by_t[r["template"]].append(r)
    for tn, rs in sorted(by_t.items()):
        out[tn] = {"n": len(rs), "acc": _nb_cv(rs, lambda r: int(r["gold"][0] == 1.0), folds),
                   "content_acc": _nb_cv(rs, _content_label, folds)}
    return out


def _content_label(r):
    """問いの向きを戻した中身の真偽。向きが混ざると見えない「語だけで分かる」近道を見つけるため。"""
    return int((r["gold"][0] == 1.0) == (r["facts"].get("polarity", "pos") == "pos"))


def giveaway_grams(rows):
    """文字のひな形ごとに、組の片側だけに決まった向きで出る 2〜4 文字の語のうち、最も多くの組を解けるもの。

    noul は中身の真偽、choice は組の役（a/b）で向きをそろえる。規則そのものに当たる語（例: 未承認）もここに出る。"""
    by_t = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["kind"] == "text":
            side = _content_label(r) if r["type"] == "noul" else int(r["pair_role"] == "a")
            by_t[r["template"]][r["pair_id"]][side] = r["state"]
    out = {}
    for tn, ps in sorted(by_t.items()):
        c = Counter()
        full = [p for p in ps.values() if len(p) == 2]
        for p in full:
            g = [{p[i][j:j + n] for n in (2, 3, 4) for j in range(len(p[i]) - n + 1)} for i in (0, 1)]
            c.update(g[1] - g[0])
            c.subtract(g[0] - g[1])
        if c:
            gram, m = max(c.items(), key=lambda kv: (abs(kv[1]), kv[0]))
            out[tn] = {"gram": gram, "hit": abs(m), "pairs": len(full), "rate": round(abs(m) / len(full), 4)}
    return out


def _nb_cv(rs, label, folds):
    """文字 2-gram の素朴ベイズの、組単位の交差検証の正答率。"""
    if rs:
        pids = sorted({r["pair_id"] for r in rs})
        fold = {p: i % folds for i, p in enumerate(pids)}
        hit = 0
        for k in range(folds):
            tr = [r for r in rs if fold[r["pair_id"]] != k]
            te = [r for r in rs if fold[r["pair_id"]] == k]
            if not te or not tr:
                continue
            cnt = {0: Counter(), 1: Counter()}
            prior = Counter()
            for r in tr:
                y = label(r)
                prior[y] += 1
                cnt[y].update(_grams(r))
            vocab = set(cnt[0]) | set(cnt[1])
            tot = {y: sum(cnt[y].values()) for y in (0, 1)}
            for r in te:
                sc = {}
                for y in (0, 1):
                    s = math.log((prior[y] + 1) / (len(tr) + 2))
                    for g in _grams(r):
                        s += math.log((cnt[y][g] + 1) / (tot[y] + len(vocab) + 1))
                    sc[y] = s
                pred = 1 if sc[1] > sc[0] else 0
                hit += int(pred == label(r))
        return round(hit / len(rs), 4)
    return None


def _grams(r):
    s, q, _ = text_of(r)
    t = s + "|" + q
    return [t[i:i + 2] for i in range(len(t) - 1)]


# ---------------------------------------------------------------- 既存データとの重なり（漏れ）
def _iter_existing(root):
    """data/ の下の jsonl と画像（independent-bench と incoming〔Hydrogen 保留〕は除く）。"""
    data = os.path.join(root, "data")
    skip = {os.path.join(data, "independent-bench"), os.path.join(data, "incoming")}
    for dp, dns, fns in os.walk(data):
        if any(dp == s or dp.startswith(s + os.sep) for s in skip) or ".old-" in dp or ".staging-" in dp:
            dns[:] = []
            continue
        dns.sort()
        for fn in sorted(fns):
            yield os.path.join(dp, fn)


_KANA = re.compile(r"[぀-ヿ]")
SHINGLE = 16


def existing_index(root=ROOT, images=True, log=None):
    """既存データの鍵: 状況＋問いの正規化文字列、長さ SHINGLE の断片（日本語を含む行だけ）、画像の sha256。"""
    idx = {"nk": set(), "sh": Counter(), "img": set(), "dh": {}, "ids": set(), "files": [], "rows": 0, "image_files": 0}
    for path in _iter_existing(root):
        if path.endswith(".jsonl"):
            idx["files"].append(os.path.relpath(path, root))
            try:
                rows = read_jsonl(path)
            except Exception:  # noqa: BLE001
                continue
            for r in rows:
                if not isinstance(r, dict):
                    continue
                idx["rows"] += 1
                if r.get("id") is not None:
                    idx["ids"].add(str(r["id"]))
                q = r.get("question")
                if q is None and isinstance(r.get("q"), dict):
                    q = r["q"].get("instructions", "")
                st = r.get("state", "")
                st = st if isinstance(st, str) else canon(st)
                idx["nk"].add(norm(st) + "|" + norm(q))
                t = norm(st) + norm(q)
                if _KANA.search(st + str(q or "")):
                    idx["sh"].update({t[i:i + SHINGLE] for i in range(0, max(0, len(t) - SHINGLE + 1))})
        elif images and path.endswith(".png"):
            idx["img"].add(file_sha256(path))
            try:
                idx["dh"][os.path.relpath(path, root)] = dhash(path)
            except Exception:  # noqa: BLE001
                pass
            idx["image_files"] += 1
    if log:
        log(f"  既存: jsonl {len(idx['files'])} 本 {idx['rows']} 行、画像 {idx['image_files']} 枚")
    return idx


def dhash(path, n=16):
    """見た目の近さを測る 256 ビットの差分ハッシュ（縮小した濃淡の、隣どうしの大小）。"""
    from PIL import Image

    with Image.open(path) as im:
        px = im.convert("L").resize((n + 1, n), Image.BILINEAR).tobytes()
    v = 0
    for y in range(n):
        for x in range(n):
            v = v << 1 | (px[y * (n + 1) + x] > px[y * (n + 1) + x + 1])
    return v


def near_images(rows, bench_dir, dh, limit=DHASH_NEAR):
    """既存の画像とよく似た画像（差分ハッシュの距離が limit 以下）と、最も近い距離。"""
    best, near = None, []
    for r in rows:
        for f in r.get("image_files") or ():
            h = dhash(os.path.join(bench_dir, f))
            if not dh:
                continue
            d, p = min(((h ^ v).bit_count(), p) for p, v in dh.items())
            if best is None or d < best[0]:
                best = (d, f, p)
            if d <= limit:
                near.append([f, p, d])
    return {"near_limit": limit, "closest": best, "near": near}


def overlap_existing(rows, idx):
    """ベンチの行と既存データの重なり。本文・画像・id の完全一致は誤り、長い断片の共有は割合を報告する。"""
    exact, img, ids, frac = [], [], [], []
    for r in rows:
        s, q, _ = text_of(r)
        if r["kind"] == "text" and norm(s) + "|" + norm(q) in idx["nk"]:
            exact.append(r["id"])
        if r["id"] in idx["ids"]:
            ids.append(r["id"])
        for h in r.get("image_sha256") or ():
            if h in idx["img"]:
                img.append(r["id"])
        t = norm(s) + norm(q)
        grams = [t[i:i + SHINGLE] for i in range(0, max(0, len(t) - SHINGLE + 1))]
        if grams:
            shared = sum(1 for g in grams if idx["sh"].get(g, 0) >= 1)
            frac.append((shared / len(grams), r["id"]))
    frac.sort(reverse=True)
    return {"exact_text": exact, "same_image": img, "same_id": ids,
            "shingle_chars": SHINGLE,
            "max_shared_shingle_frac": round(frac[0][0], 4) if frac else 0.0,
            "rows_over_0.3_shared": [i for f, i in frac if f > 0.3],
            "mean_shared_shingle_frac": round(sum(f for f, _ in frac) / len(frac), 4) if frac else 0.0}


def guard_scan(root=ROOT):
    """学習・評価・教材づくりのコードと runs の設定が、ベンチのパスを参照していないか。"""
    hits = []
    pat = re.compile(r"independent[-_]bench")
    mine = {os.path.join(root, p) for p in CODE_FILES} | {
        os.path.join(root, "jevdistill", "eval_guard.py"),
        os.path.join(root, "scripts", "make_independent_bench.py"),
        os.path.join(root, "scripts", "predict_independent_bench.py"),
        os.path.join(root, "tests", "test_independent_bench.py")}
    for sub in ("scripts", "jevdistill", "tests"):
        d = os.path.join(root, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if p in mine or not fn.endswith((".py", ".sh", ".json", ".plist")):
                continue
            try:
                with open(p, encoding="utf-8", errors="ignore") as fh:
                    if pat.search(fh.read()):
                        hits.append(os.path.relpath(p, root))
            except OSError:
                pass
    runs = os.path.join(root, "runs")
    if os.path.isdir(runs):
        for dp, dns, fns in os.walk(runs):
            # reports は検査出力で、除外した禁止パスの記録を含みうる。設定ではないので走査しない。
            dns[:] = [d for d in dns if d != "reports"]
            depth = os.path.relpath(dp, runs).count(os.sep)
            if depth >= 2:
                dns[:] = []
            for fn in fns:
                if fn.endswith(".json") and os.path.getsize(os.path.join(dp, fn)) < 2_000_000:
                    try:
                        with open(os.path.join(dp, fn), encoding="utf-8", errors="ignore") as fh:
                            if pat.search(fh.read()):
                                hits.append(os.path.relpath(os.path.join(dp, fn), root))
                    except OSError:
                        pass
    return hits


def compat_check(rows, model_dir=None):
    """本番の shim で問いの文字列とラベル数が作れるか（重み・トークナイザは読まない）。shim が無ければ None。"""
    from .h2o_prompt import DEFAULT_MODEL, H2OPrompt, row_to_question

    model_dir = model_dir or DEFAULT_MODEL
    if not os.path.exists(os.path.join(model_dir, "h2o_lightning_shim.py")):
        return None
    pr = H2OPrompt(model_dir)
    bad, n_img, n_txt, n_labels = [], 0, 0, Counter()
    for r in rows:
        try:
            if "q" in r:
                text, names, labels = pr.image_prompt(r.get("state", ""), r["q"], len(r["images"]))
                n_img += 1
                if list(names) != list(r["q"]["criteria"].keys()):
                    bad.append((r["id"], "選択肢名の並びが q と違う"))
            else:
                q, perm = row_to_question(r)
                text, names, labels = pr.text_prompt(r.get("state", ""), q)
                n_txt += 1
                if r["type"] == "choice" and list(names) != list(r["option_keys"]):
                    bad.append((r["id"], "選択肢名が option_keys と違う"))
                if r["type"] == "noul" and [r["options"][j] for j in perm] != ["true", "false"]:
                    bad.append((r["id"], "noul の並べ替えが合わない"))
            if len(labels) != len(r["gold"]):
                bad.append((r["id"], f"ラベル数 {len(labels)} != 選択肢 {len(r['gold'])}"))
            n_labels[len(labels)] += 1
        except Exception as e:  # noqa: BLE001
            bad.append((r["id"], f"{type(e).__name__}: {e}"))
    return {"text_prompts": n_txt, "image_prompts": n_img, "labels": dict(sorted(n_labels.items())), "bad": bad[:20],
            "n_bad": len(bad)}


def full_check(bench_dir, existing=True, rerender=False, compat=True, regen=False, log=print):
    rows, man = load_bench(bench_dir)
    rep = {"bench_dir": _published(bench_dir), "bench": man.get("bench"), "digest": man.get("digest")}
    rep["manifest_errors"] = verify_manifest(bench_dir, rows, man)
    errs, warns, stats = check_rows(rows, bench_dir, rerender_images=rerender)
    rep.update({"errors": errs[:200], "n_errors": len(errs), "warnings": warns[:200], "stats": stats})
    if man.get("code_sha256") != code_sha():
        rep["warnings"].append("生成コードが manifest の記録から変わった（固定版は作り直さない。check の再計算は今のコード）")
    rep["bias"] = bias_report(rows)
    rep["warnings"] += rep["bias"]["warnings"]
    if existing:
        idx = existing_index(log=log)
        rep["existing_sources"] = idx["files"]
        rep["existing_overlap"] = overlap_existing(rows, idx)
        ov = rep["existing_overlap"]
        ov["images"] = near_images(rows, bench_dir, idx["dh"])
        if ov["images"]["near"]:
            rep["warnings"].append(f"既存の画像と見た目がよく似た画像: {len(ov['images']['near'])}")
        if ov["exact_text"] or ov["same_image"] or ov["same_id"]:
            rep["n_errors"] += len(ov["exact_text"]) + len(ov["same_image"]) + len(ov["same_id"])
            rep["errors"].append(f"既存データとの重なり: 文字 {len(ov['exact_text'])}、画像 {len(ov['same_image'])}、"
                                 f"id {len(ov['same_id'])}")
        if ov["rows_over_0.3_shared"]:
            rep["warnings"].append(f"既存データと長い断片を 3 割以上共有する行: {len(ov['rows_over_0.3_shared'])}")
    rep["guard_hits"] = guard_scan()
    if rep["guard_hits"]:
        rep["n_errors"] += len(rep["guard_hits"])
        rep["errors"].append(f"ベンチのパスを参照する学習・評価側のファイル: {rep['guard_hits']}")
    if compat:
        try:
            rep["compat"] = compat_check(rows)
        except Exception as e:  # noqa: BLE001
            rep["compat"] = {"error": f"{type(e).__name__}: {e}"}
        c = rep["compat"] or {}
        if c.get("n_bad") or c.get("error"):
            rep["n_errors"] += c.get("n_bad") or 1
            rep["errors"].append("本番 shim で作れない問いがある")
    if regen:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v1")
            _, m2 = generate(out, seed=man["seed"], log=lambda *a: None)
            same = m2["digest"] == man["digest"]
            rep["regenerated_digest"] = m2["digest"]
            rep["regenerated_same"] = same
            if not same:
                rep["n_errors"] += 1
                rep["errors"].append("同じ seed で作り直した結果が固定版と違う")
            _chmod_tree(out, writable=True)
    rep["n_errors"] += len(rep["manifest_errors"])
    rep["ok"] = rep["n_errors"] == 0
    return rep


# ---------------------------------------------------------------- 予測の読み込みと採点
def load_predictions(path):
    """{"id","p"}、{"row":{"id"},"p"}（h2o_eval.run）、{"id","answer"} のどれでもよい。同じ id が 2 回あれば誤り。"""
    preds = {}
    dup = []
    for r in read_jsonl(path):
        rid = r.get("id") if "id" in r else (r.get("row") or {}).get("id")
        if rid is None:
            continue
        rid = str(rid)
        if rid in preds:
            dup.append(rid)
        if r.get("p") is not None:
            preds[rid] = {"p": [float(x) for x in r["p"]]}
        elif r.get("answer") is not None:
            preds[rid] = {"answer": str(r["answer"])}
        else:
            preds[rid] = {"skipped": r.get("skipped") or "no_p"}
    if dup:
        raise ValueError(f"予測に同じ id が複数ある: {dup[:5]}")
    return preds


def _p_for(row, pred):
    n = len(row["gold"])
    if pred is None or "skipped" in pred:
        return None, "missing" if pred is None else "skipped"
    if "p" in pred:
        p = pred["p"]
        if len(p) != n:
            return None, "bad_length"
        if not all(math.isfinite(x) and x >= 0 for x in p) or sum(p) <= 0:
            return None, "bad_value"
        s = sum(p)
        return [x / s for x in p], None
    a = pred["answer"].strip()
    names = list((row.get("q") or {}).get("criteria", {}).keys()) if "q" in row else list(row.get("option_keys") or row["options"])
    labels = [chr(ord("A") + i) for i in range(n)]
    if a in names:
        k = names.index(a)
    elif a in labels:
        k = labels.index(a)
    elif row["type"] == "noul" and a.lower() in ("true", "yes", "はい"):
        k = 0
    elif row["type"] == "noul" and a.lower() in ("false", "no", "いいえ"):
        k = 1
    else:
        return None, "bad_answer"
    return [1.0 if i == k else 0.0 for i in range(n)], None


def per_row_results(rows, preds, overconf=OVERCONF):
    from .h2o_eval import correct

    out = []
    for r in rows:
        p, why = _p_for(r, preds.get(r["id"]))
        if p is None:
            out.append({"id": r["id"], "row": r, "missing": why, "correct": False, "p": None})
            continue
        ok = correct(p, r["gold"])
        conf = max(p)
        out.append({"id": r["id"], "row": r, "missing": None, "correct": ok, "p": p, "conf": conf,
                    "p_gold": p[r["gold"].index(1.0)], "overconfident": (not ok) and conf >= overconf})
    return out


def block(rs):
    from .h2o_eval import _metrics

    done = [x for x in rs if x["missing"] is None]
    out = {"n": len(rs), "missing": len(rs) - len(done),
           "acc": round(sum(x["correct"] for x in rs) / len(rs), 4) if rs else None}
    m = _metrics([x["p"] for x in done], [x["row"]["gold"] for x in done])
    out.update({k: round(v, 4) for k, v in m.items() if k in ("brier", "nll", "ece")})
    out["overconfident"] = sum(1 for x in done if x["overconfident"])
    out["overconfident_rate"] = round(out["overconfident"] / len(rs), 4) if rs else None
    wrong = [x for x in done if not x["correct"]]
    out["mean_conf_when_wrong"] = round(sum(x["conf"] for x in wrong) / len(wrong), 4) if wrong else None
    pairs = defaultdict(list)
    for x in rs:
        pairs[x["row"]["pair_id"]].append(x["correct"])
    full = [v for v in pairs.values() if len(v) == 2]
    out["pairs"] = len(full)
    out["pair_both"] = sum(all(v) for v in full)
    out["pair_acc"] = round(out["pair_both"] / len(full), 4) if full else None
    out["pair_one"] = sum(1 for v in full if sum(v) == 1)
    return out


def score(rows, preds, overconf=OVERCONF, list_ids=False):
    per = per_row_results(rows, preds, overconf)
    rep = {"bench": VERSION, "overconf_threshold": overconf, "overall": block(per)}
    for key in ("domain", "template", "kind", "type"):
        g = defaultdict(list)
        for x in per:
            g[x["row"][key]].append(x)
        rep[f"by_{key}"] = {k: block(v) for k, v in sorted(g.items())}
    tags = defaultdict(list)
    for x in per:
        for t in x["row"].get("tags") or ():
            tags[t].append(x)
    rep["by_tag"] = {k: block(v) for k, v in sorted(tags.items())}
    rep["missing_reasons"] = dict(Counter(x["missing"] for x in per if x["missing"]))
    if list_ids:
        rep["wrong_ids"] = [x["id"] for x in per if not x["correct"]]
        rep["overconfident_ids"] = [x["id"] for x in per if x.get("overconfident")]
    return rep, per


def _binom_two_sided(k, n):
    """McNemar の正確検定（不一致 n 件のうち k 件が片方向）。"""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(rows, base_preds, cand_preds, overconf=OVERCONF, domain_tol=0.05, alpha=0.05, list_ids=False):
    """基準（例: 元の H2O 8bit）と最終候補の退行判定。

    incomplete … どちらかに予測の欠け・不正な値がある（欠けは誤答として数えたうえで判定しない）
    reject     … (1) 行の正誤の不一致で候補が有意に悪い（McNemar の正確検定 p < alpha）、
                 (2) どれかの分野で両問正解率が domain_tol 以上下がった、
                 (3) 全体の両問正解率が下がり、両問正解の組の退行が改善より多い、
                 (4) 過信（誤答で最大確率 ≥ overconf）が max(3, 基準の 1 割) より多く増えた
    pass       … どれにも当たらない
    """
    b_rep, b = score(rows, base_preds, overconf)
    c_rep, c = score(rows, cand_preds, overconf)
    bm = {x["id"]: x for x in b}
    cm = {x["id"]: x for x in c}
    new_wrong = [i for i in bm if bm[i]["correct"] and not cm[i]["correct"]]
    fixed = [i for i in bm if not bm[i]["correct"] and cm[i]["correct"]]
    pb, pc = defaultdict(list), defaultdict(list)
    for x in b:
        pb[x["row"]["pair_id"]].append(x["correct"])
    for x in c:
        pc[x["row"]["pair_id"]].append(x["correct"])
    pair_reg = sorted(p for p in pb if all(pb[p]) and not all(pc[p]))
    pair_fix = sorted(p for p in pb if not all(pb[p]) and all(pc[p]))
    new_over = [i for i in cm if cm[i].get("overconfident") and not bm[i].get("overconfident")]
    p_mc = _binom_two_sided(len(new_wrong), len(new_wrong) + len(fixed))
    reasons = []
    if len(new_wrong) > len(fixed) and p_mc < alpha:
        reasons.append(f"行の退行が有意（新しい誤答 {len(new_wrong)} / 改善 {len(fixed)}、McNemar p={p_mc:.4f}）")
    dom = {}
    for d in sorted(set(r["domain"] for r in rows)):
        bd, cd = b_rep["by_domain"][d], c_rep["by_domain"][d]
        dom[d] = {"acc": [bd["acc"], cd["acc"]], "pair_acc": [bd["pair_acc"], cd["pair_acc"]],
                  "overconfident": [bd["overconfident"], cd["overconfident"]],
                  "pair_regressions": sum(1 for p in pair_reg if p in {r["pair_id"] for r in rows if r["domain"] == d})}
        if bd["pair_acc"] is not None and cd["pair_acc"] is not None and bd["pair_acc"] - cd["pair_acc"] >= domain_tol - 1e-12:
            reasons.append(f"{d}（{DOMAIN_JA[d]}）の両問正解率が {bd['pair_acc']:.3f} → {cd['pair_acc']:.3f}")
    bo, co = b_rep["overall"], c_rep["overall"]
    if co["pair_acc"] < bo["pair_acc"] and len(pair_reg) > len(pair_fix):
        reasons.append(f"全体の両問正解率が {bo['pair_acc']:.3f} → {co['pair_acc']:.3f}（退行 {len(pair_reg)} 組 / 改善 {len(pair_fix)} 組）")
    if co["overconfident"] - bo["overconfident"] > max(3, 0.1 * bo["overconfident"]):
        reasons.append(f"過信が {bo['overconfident']} → {co['overconfident']}")
    incomplete = []
    if bo["missing"]:
        incomplete.append(f"基準の予測が {bo['missing']} 行欠けている")
    if co["missing"]:
        incomplete.append(f"候補の予測が {co['missing']} 行欠けている")
    verdict = "incomplete" if incomplete else ("reject" if reasons else "pass")
    out = {"bench": VERSION, "verdict": verdict, "reasons": reasons, "incomplete": incomplete,
           "rule": {"domain_tol": domain_tol, "alpha": alpha, "overconf": overconf},
           "base": {"overall": bo}, "cand": {"overall": co},
           "rows": {"new_wrong": len(new_wrong), "fixed": len(fixed), "mcnemar_p": round(p_mc, 6)},
           "pairs": {"regressed_both_correct": len(pair_reg), "newly_both_correct": len(pair_fix)},
           "overconfident": {"base": bo["overconfident"], "cand": co["overconfident"], "new": len(new_over)},
           "by_domain": dom,
           "delta_by_template": {t: {"acc": [b_rep["by_template"][t]["acc"], c_rep["by_template"][t]["acc"]],
                                     "pair_acc": [b_rep["by_template"][t]["pair_acc"], c_rep["by_template"][t]["pair_acc"]]}
                                 for t in sorted(b_rep["by_template"])}}
    if list_ids:
        out["ids"] = {"new_wrong": sorted(new_wrong), "fixed": sorted(fixed), "pair_regressed": pair_reg,
                      "new_overconfident": sorted(new_over)}
    return out


# ---------------------------------------------------------------- 台帳（候補の選抜に使わないための記録）
def ledger_check_and_append(entry, max_candidates=3, override=None, path=LEDGER):
    """同じ版・同じ digest で採点した、基準以外の予測ファイルの種類が max_candidates を超えたら止める。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    past = read_jsonl(path) if os.path.exists(path) else []
    same = [e for e in past if e.get("digest") == entry["digest"] and e.get("role") == "candidate"]
    shas = {e["pred_sha256"] for e in same}
    if entry.get("role") == "candidate" and entry["pred_sha256"] not in shas and len(shas) >= max_candidates and not override:
        raise SystemExit(f"このベンチ（{entry['digest'][:12]}）で採点した候補が既に {len(shas)} 種類ある。最終評価を候補の選抜に"
                         f"使わない方針のため止める。やむを得ない場合は --override \"理由\" を付ける（台帳に残る）。")
    entry = dict(entry, time=time.strftime("%Y-%m-%dT%H:%M:%S"), override=override)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
