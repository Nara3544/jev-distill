"""H2O の基準（元の 8bit）と候補の評価結果を比べ、採用してよいかを判定する（#1）。mlx も torch も import しない。

方針は「疑わしければ採用しない」。次のどれかに当たると比較不成立（status="incomplete"、adopt=False）:
  - 必須の評価セット・設定・行・集計・遅延・メモリが欠ける、型が違う、非有限（NaN / inf）
  - 基準と候補で入力が違う（行の中身・並び・ID・正解・教師分布・タグ・トークン数・設定・プロンプト設定・ラベル）
  - 行が飛ばされた、ID や中身が重複した、確率が分布になっていない、画像の対照ペアが2行でない・正解が同じ
  - 結果ファイルの集計値が、同じファイルの行から計算し直した値と一致しない
  - 必須の区分（GROUPS）の行が MIN_ROWS 未満（標本不足は「採用可」ではなく保留）
  - 一度に2つ以上を変えた（モデル・アダプタ・画像特徴の再利用）
比較が成立したら、行ごとの退行（正解→誤答）、画像ペアの退行、区分別の正答数、集計指標・遅延・メモリの悪化を
調べ、1つでもあれば status="reject"。正誤は h2o_eval.correct（予測の同率は誤答）に統一する。

画面の中身は保存せず、行と画像のハッシュだけを残す。
"""
import hashlib
import json
import math
import platform
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import ui32

SETS = ("ja", "screens", "val", "val_kl", "jeval")
# 明示したときだけ使う補助のセット。指定したら必須（欠けても、壊れていても合格にしない）。
OPTIONAL_SETS = (ui32.SET,)
# Conservative screening floors, not statistical significance guarantees.
MIN_ROWS = 10
GROUPS = ("heldout_template", "heldout_font", "small_text", "digits",
          "similar_buttons", "position_swap", "anonymous_ui")
# 評価 CLI が文字のセットを無作為に間引くときの乱数（設定として記録し、基準と候補でそろえる）
SAMPLE_SEED = 0
SETTINGS = ("max_tokens", "blind", "limit", "sample_seed", "sets", "pixels", "prompt", "labels",
            "system", "machine", "python", "versions")
VERSIONED = ("mlx", "mlx-vlm", "transformers", "Pillow", "numpy")
ROW_FIELDS = ("id", "key", "tags", "pair", "tokens", "gold", "target", "skipped", "names", "labels", "prompt", "ui32")
SUMMARY_KEYS = ("n", "n_scored", "acc", "nll", "brier", "ece", "teacher_kl", "teacher_agree")
BLOCK_KEYS = ("n", "pairs", "acc", "nll", "brier", "ece", "pair_acc", "blind_acc", "image_gain")
COMPARED_BLOCKS = ("image", "image_heldout_templates", "image_heldout_font")
PROB_TOL = 1e-4
SUMMARY_TOL = 1e-9
MODEL_SUFFIXES = (".json", ".safetensors", ".jinja", ".py", ".txt", ".model")


def digest(obj, allow_nan=False):
    # Preserve option order, including insertion order of criteria mappings.
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, allow_nan=allow_nan).encode()).hexdigest()


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def artifact(folder):
    """モデル・アダプタのフォルダの指紋。tokenizer/ などの下位フォルダも含める（隠しファイルと __pycache__ は除く）。"""
    root = Path(folder)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in MODEL_SUFFIXES
                   and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts))
    if not files:
        raise ValueError(f"モデルのファイルが無い: {folder}")
    return digest([(p.relative_to(root).as_posix(), checksum(p)) for p in files])


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def manifest(args, st):
    node = platform.node()
    return dict(model=artifact(args.model), adapter=artifact(args.adapter) if args.adapter else None,
                settings=dict(max_tokens=args.max_tokens, blind=not args.no_blind, limit=args.limit,
                              sample_seed=SAMPLE_SEED, sets=[s.strip() for s in args.sets.split(",") if s.strip()],
                              pixels=[st.min_pixels, st.max_pixels],
                              # 温度・ラベル・テンプレートを含む serve_config と、読み出すラベルのトークン
                              prompt=digest(st.prompt.cfg), labels=dict(st.label_ids),
                              system=platform.platform(), machine=digest(node) if node else None,
                              python=platform.python_version(),
                              versions={k: _version(k) for k in VERSIONED}),
                sets={})


def records(recs, image_digest=None):
    """評価の行（h2o_eval.run の戻り）を、比較用に保存する形へ。画像は中身のハッシュだけ。"""
    if image_digest is None:
        from .h2o_student import resolve

        def image_digest(path):
            return checksum(resolve(path))

    data = []
    for rec in recs:
        row = rec["row"]
        tags = set(row.get("eval_tags") or [])
        if row.get("heldout_template"):
            tags.add("heldout_template")
        if row.get("font", "train_fonts") != "train_fonts":
            tags.add("heldout_font")
        data.append(dict(id=row["id"], pair=row.get("pair_id"), tags=sorted(tags),
                         key=digest([row, [image_digest(p) for p in row.get("images", [])]], allow_nan=True),
                         gold=row.get("gold"), target=row.get("target"), p=rec.get("p"), blind=rec.get("p_blind"),
                         skipped=rec.get("skipped"), tokens=rec["n_tokens"],
                         # 実際に渡した入力（h2o_eval.input_fingerprint）と、ui32 の組の情報
                         names=rec.get("names"), labels=rec.get("labels"), prompt=rec.get("prompt"),
                         ui32=row.get("ui32")))
    return dict(hash=digest([r["key"] for r in data]), rows=data)


# ---------------------------------------------------------------- 検査の部品
def _real(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def finite(tree):
    """入れ子の中の数がすべて有限か（NaN / inf を1つでも含めば False）。"""
    if isinstance(tree, dict):
        return all(map(finite, tree.values()))
    if isinstance(tree, (list, tuple)):
        return all(map(finite, tree))
    return not isinstance(tree, float) or math.isfinite(tree)


def _dist(p, n, what):
    if (not isinstance(p, list) or len(p) != n or n < 2 or not all(_real(x) and x >= 0 for x in p)
            or abs(sum(p) - 1) > PROB_TOL):
        raise ValueError(what + " probability")


def _weights(g, what):
    if not isinstance(g, list) or len(g) < 2 or not all(_real(x) and x >= 0 for x in g) or sum(g) <= 0:
        raise ValueError(what)


def _argmax_set(g):
    top = max(g)
    return frozenset(i for i, x in enumerate(g) if x == top)


def _same(stored, fresh, keys, what):
    """結果ファイルの集計値が、行から計算し直した値と一致するか。片方だけにある指標も不一致とする。"""
    for k in keys:
        if (k in stored) != (k in fresh):
            raise ValueError(f"{what} summary mismatch: {k}")
        if k not in fresh:
            continue
        a, b = stored[k], fresh[k]
        if a is None or b is None:
            if a is not b:
                raise ValueError(f"{what} summary mismatch: {k}")
            continue
        if not (_real(a) and _real(b)) or abs(a - b) > SUMMARY_TOL * max(1.0, abs(b)):
            raise ValueError(f"{what} summary mismatch: {k}")


def _recs(rows, field="p"):
    """保存された行を h2o_eval の集計関数に渡せる形へ戻す（集計を計算し直すため）。"""
    out = []
    for r in rows:
        rec = {"row": {"id": r["id"], "gold": r["gold"], "target": r["target"], "pair_id": r["pair"]},
               "p": r[field], "ms": 1.0, "n_tokens": r["tokens"], "bucket": "rows"}
        if r.get("blind") is not None:
            rec["p_blind"] = r["blind"]
        out.append(rec)
    return out


def _check_settings(a, b, required=SETS):
    settings = a.get("settings")
    if not isinstance(settings, dict) or not isinstance(b.get("settings"), dict):
        raise ValueError("missing settings")
    for k in SETTINGS:
        if settings.get(k) is None or b["settings"].get(k) is None:
            raise ValueError("missing setting " + k)
    diff = sorted(k for k in set(settings) | set(b["settings"]) if settings.get(k) != b["settings"].get(k))
    if diff:
        raise ValueError("input settings differ: " + ",".join(diff))
    if settings["blind"] is not True:
        raise ValueError("blind control required")
    versions = settings["versions"]
    if not isinstance(versions, dict) or any(not versions.get(k) for k in VERSIONED):
        raise ValueError("missing versions")
    if not set(required) <= set(settings["sets"]):
        raise ValueError("required sets not requested")
    unknown = sorted(set(settings["sets"]) - set(SETS) - set(OPTIONAL_SETS))
    if unknown:
        raise ValueError("unknown sets requested: " + ",".join(unknown))
    for side in (a, b):
        # 指定していないセットの結果を混ぜない・指定したセットを黙って落とさない
        names = set(side.get("sets") or {})
        if names - set(settings["sets"]):
            raise ValueError("results for unrequested sets: " + ",".join(sorted(names - set(settings["sets"]))))
        missing = [s for s in settings["sets"] if s in OPTIONAL_SETS and s not in names]
        if missing:
            raise ValueError("requested sets missing: " + ",".join(missing))
    if not isinstance(settings["labels"], dict) or not settings["labels"]:
        raise ValueError("missing labels")


def _check_rows(name, x, y, settings):
    """1つの評価セットについて、基準と候補の行が同じ入力・同じ並びか、値が正しい形かを確かめる。"""
    rows, other = x["rows"], y["rows"]
    if not isinstance(rows, list) or not isinstance(other, list) or len(rows) < MIN_ROWS:
        raise ValueError(name + " insufficient rows")
    if len(rows) != len(other):
        raise ValueError(name + " row count")
    for side in (x, y):
        keys = [r["key"] for r in side["rows"]]
        if side["hash"] != digest(keys):
            raise ValueError(name + " hash")
        if len(set(keys)) != len(keys) or len({r["id"] for r in side["rows"]}) != len(keys):
            raise ValueError(name + " duplicate rows")
    if x["hash"] != y["hash"]:
        raise ValueError(name + " hash")
    for u, v in zip(rows, other, strict=True):
        for k in ROW_FIELDS:
            if u.get(k) != v.get(k):
                raise ValueError(f"{name} mismatch {k}: {u.get('id')}")
        if u["skipped"]:
            raise ValueError(f"{name} skipped: {u['id']}")
        if not isinstance(u["tags"], list) or u["tags"] != sorted(set(u["tags"])) \
                or not all(isinstance(t, str) and t for t in u["tags"]):
            raise ValueError(f"{name} tags: {u['id']}")
        if not isinstance(u["tokens"], int) or isinstance(u["tokens"], bool) or u["tokens"] <= 0:
            raise ValueError(f"{name} tokens: {u['id']}")
        if u["gold"] is None:
            if name != "val_kl":
                raise ValueError(f"{name} missing gold: {u['id']}")
        else:
            _weights(u["gold"], f"{name} gold {u['id']}")
        if u["target"] is not None:
            _weights(u["target"], f"{name} target {u['id']}")
        if name == "val_kl" and u["target"] is None:
            raise ValueError(f"val_kl missing target: {u['id']}")
        ref = u["gold"] if u["gold"] is not None else u["target"]
        if u["target"] is not None and len(u["target"]) != len(ref):
            raise ValueError(f"{name} target length: {u['id']}")
        fields = ("p", "blind") if name == "screens" and settings["blind"] else ("p",)
        for k in fields:
            if u.get(k) is None or v.get(k) is None:
                raise ValueError(f"{name} missing {k}: {u['id']}")
            _dist(u[k], len(ref), f"{name} {k} {u['id']}")
            _dist(v[k], len(ref), f"{name} {k} {u['id']}")
    if name == "screens":
        pairs = defaultdict(list)
        for u in rows:
            if not isinstance(u["pair"], str) or not u["pair"]:
                raise ValueError("screens missing pair: " + str(u["id"]))
            pairs[u["pair"]].append(u)
        for key, members in pairs.items():
            if len(members) != 2:
                raise ValueError("incomplete pair " + key)
            g0, g1 = (m["gold"] for m in members)
            if len(g0) != len(g1) or _argmax_set(g0) == _argmax_set(g1):
                raise ValueError("pair is not a contrast " + key)


def _one_change(base, cand):
    """一度に変えたのが1つ以下か。値を変えないはずの比較（同じモデル・アダプタ）なら True。"""
    a, b = base["manifest"], cand["manifest"]
    if not isinstance(a["model"], str) or not a["model"] or not isinstance(b["model"], str) or not b["model"]:
        raise ValueError("model fingerprint")
    if a["adapter"] is not None:
        raise ValueError("baseline must not use an adapter")
    caches = [obj.get("repeat_cache_mib", 0) for obj in (base, cand)]
    if any(not isinstance(c, int) or isinstance(c, bool) or c < 0 for c in caches):
        raise ValueError("repeat cache setting")
    changes = sum((a["model"] != b["model"], b["adapter"] is not None, caches[0] != caches[1]))
    if changes > 1:
        raise ValueError("multiple changes")
    return a["model"] == b["model"] and a["adapter"] == b["adapter"]


def _compare_ui32(base, cand, report, exact):
    """ui32（Issue #11 追記）: 行・組・shim の入力を検査し、退行・左右両側の退行・新規の意味反転を数える。"""
    name = ui32.SET
    x, y = base["manifest"]["sets"][name], cand["manifest"]["sets"][name]
    rows, other = x["rows"], y["rows"]
    if not isinstance(rows, list) or not isinstance(other, list) or len(rows) != len(other):
        raise ValueError(name + " row count")
    for side in (x, y):
        keys = [r["key"] for r in side["rows"]]
        if side["hash"] != digest(keys) or len(set(keys)) != len(keys):
            raise ValueError(name + " hash")
    if x["hash"] != y["hash"]:
        raise ValueError(name + " hash")
    for u, v in zip(rows, other, strict=True):
        for k in ROW_FIELDS:
            if u.get(k) != v.get(k):
                raise ValueError(f"{name} mismatch {k}: {u.get('id')}")
        for r in (u, v):
            if r["skipped"] or r.get("p") is None:
                # 未回答は除外しない: 誤答として数えたうえで、比較は不成立にする
                report["missing"].append(f"{name} unanswered: {r['id']}")
            else:
                _dist(r["p"], 2, f"{name} p {r['id']}")
    ui32.validate_records(rows)
    items = [[dict(id=r["id"], gold=r["gold"], p=None if r["skipped"] else r.get("p"), ui32=r["ui32"]) for r in rs]
             for rs in (rows, other)]
    fresh = [ui32.summarize(it) for it in items]
    _same(base[name], fresh[0], ui32.SUMMARY_KEYS, "base " + name)
    _same(cand[name], fresh[1], ui32.SUMMARY_KEYS, "candidate " + name)
    found = ui32.compare(*items)
    report[name] = dict(base=fresh[0], candidate=fresh[1], **found)
    for k, ids in found.items():
        if ids:
            report["worse"].append(f"{name} {k}: {len(ids)}")
    if exact:
        for u, v in zip(*items):
            if u["p"] is not None and v["p"] is not None and max(abs(i - j) for i, j in zip(u["p"], v["p"])) > 1e-6:
                report["worse"].append(f"{name} changed output {u['id']}")


def validate(base, cand, report):
    from .h2o_eval import correct, image_block, summarize

    if not finite([base, cand]):
        raise ValueError("non-finite")
    a, b = base["manifest"], cand["manifest"]
    _check_settings(a, b)
    settings = a["settings"]
    exact = _one_change(base, cand)
    for side in (a, b):
        if not set(SETS) <= set(side["sets"]):
            raise ValueError("required sets")
    for name in SETS:
        x, y = a["sets"][name], b["sets"][name]
        _check_rows(name, x, y, settings)
        rows, other = x["rows"], y["rows"]
        # 集計値は行から計算し直す。結果ファイルの値と違えば不成立、比較には計算し直した値を使う
        fresh = {}
        for label, obj, rs in (("base", base, rows), ("candidate", cand, other)):
            if name == "screens":
                summary = summarize(_recs(rs))
                _same(obj[name], summary, SUMMARY_KEYS, f"{label} {name}")
                blocks = {}
                for block in COMPARED_BLOCKS:
                    need = {"image": None, "image_heldout_templates": "heldout_template",
                            "image_heldout_font": "heldout_font"}[block]
                    picked = [r for r in rs if need is None or need in r["tags"]]
                    blocks[block] = image_block(_recs(picked))
                    _same(obj[name][block], blocks[block], BLOCK_KEYS, f"{label} {name} {block}")
                fresh[label] = (summary, blocks)
            else:
                summary = summarize(_recs(rs))
                _same(obj[name], summary, SUMMARY_KEYS, f"{label} {name}")
                fresh[label] = (summary, {})
        groups = defaultdict(list)
        for u, v in zip(rows, other, strict=True):
            for k in (("p", "blind") if name == "screens" else ("p",)):
                p, q = u[k], v[k]
                delta = max(abs(i - j) for i, j in zip(p, q))
                report["max_diff"] = max(report["max_diff"], delta)
                if exact and (delta > 1e-6 or _argmax_set(p) != _argmax_set(q)):
                    report["worse"].append(f"{name} changed output {u['id']}")
            if u["gold"] is None:
                continue
            ok = (correct(u["p"], u["gold"]), correct(v["p"], u["gold"]))
            if ok == (True, False):
                report["regressions"].append([name, u["id"]])
            for tag in u["tags"]:
                groups[tag].append(ok)
        if name == "screens":
            pairs = defaultdict(list)
            for u, v in zip(rows, other, strict=True):
                pairs[u["pair"]].append((correct(u["p"], u["gold"]), correct(v["p"], u["gold"])))
            for key, vals in pairs.items():
                if all(i for i, _ in vals) and not all(j for _, j in vals):
                    report["pair_regressions"].append(key)
            for tag in GROUPS:
                vals = groups[tag]
                report["groups"][tag] = dict(n=len(vals), base=sum(i for i, _ in vals),
                                             candidate=sum(j for _, j in vals))
                if len(vals) < MIN_ROWS:
                    report["missing"].append(f"insufficient tagged screens: {tag} ({len(vals)} < {MIN_ROWS})")
                elif report["groups"][tag]["candidate"] < report["groups"][tag]["base"]:
                    report["worse"].append("screens group " + tag)
        (bs, bb), (cs, cb) = fresh["base"], fresh["candidate"]
        if "acc" in bs:
            if len([u for u in rows if u["gold"] is not None]) < MIN_ROWS:
                raise ValueError(name + " insufficient gold rows")
            for k in ("acc", "nll", "brier", "ece"):
                diff = cs[k] - bs[k]
                if diff < 0 if k == "acc" else diff > (0.01 if k == "ece" else 1e-8):
                    report["worse"].append(name + " " + k)
        if name == "val_kl":
            if "teacher_kl" not in bs:
                raise ValueError("val_kl teacher KL")
            if cs["teacher_kl"] > bs["teacher_kl"]:
                report["worse"].append("teacher KL")
        for block in bb:
            for obj in (bb[block], cb[block]):
                if obj["n"] < MIN_ROWS or 2 * obj["pairs"] != obj["n"]:
                    raise ValueError(block + " incomplete sample")
                if settings["blind"] and obj.get("blind_acc") is None:
                    raise ValueError(block + " blind control")
            for field in ("acc", "pair_acc", "nll", "brier", "ece"):
                diff = cb[block][field] - bb[block][field]
                if (field in ("acc", "pair_acc") and diff < 0 or field in ("nll", "brier") and diff > 1e-8
                        or field == "ece" and diff > .01):
                    report["worse"].append(block + " " + field)
    if ui32.SET in settings["sets"]:
        _compare_ui32(base, cand, report, exact)
    lat = base["latency_all"]
    if not isinstance(lat, dict) or "image" not in lat or lat.keys() != cand["latency_all"].keys():
        raise ValueError("latency")
    for k, v in lat.items():
        other = cand["latency_all"][k]
        values = (v["p50"], v["p95"], other["p50"], other["p95"])
        if (not all(_real(z) and z > 0 for z in values) or not isinstance(v["n"], int) or v["n"] <= 0
                or v["n"] != other["n"]):
            raise ValueError("latency sample " + k)
        if other["p95"] > 1.05 * v["p95"]:
            report["worse"].append(k + " latency")
    m, n = base["memory"], cand["memory"]
    if m["phys_footprint_peak_scope"] != n["phys_footprint_peak_scope"]:
        raise ValueError("memory scope")
    k = "phys_footprint_peak_gb"
    if not (_real(m[k]) and _real(n[k])) or min(m[k], n[k]) <= 0:
        raise ValueError("memory")
    if n[k] > m[k] + .3:
        report["worse"].append("memory")


def _status(report):
    report["status"] = "incomplete" if report["missing"] else "reject" if any(
        report[k] for k in ("worse", "regressions", "pair_regressions")) else "pass"
    report["adopt"] = report["status"] == "pass"
    return report


def gate_ui32(base, cand):
    """ui32 だけのふるい（本評価の代わりにはしない）。設定・モデルの変更・行・組・shim の入力を確かめてから数える。"""
    report = dict(adopt=False, missing=[], worse=[], regressions=[], pair_regressions=[], scope="ui32 screening only")
    try:
        if not finite([base, cand]):
            raise ValueError("non-finite")
        _check_settings(base["manifest"], cand["manifest"], required=(ui32.SET,))
        _compare_ui32(base, cand, report, _one_change(base, cand))
    except (KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError, ZeroDivisionError) as exc:
        report["missing"].append(f"{type(exc).__name__}: {exc}")
    return _status(report)


def gate(base, cand):
    report = dict(adopt=False, missing=[], worse=[], regressions=[], pair_regressions=[], groups={}, max_diff=0.)
    try:
        validate(base, cand, report)
    except (KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError, ZeroDivisionError) as exc:
        report["missing"].append(f"{type(exc).__name__}: {exc}")
    return _status(report)
