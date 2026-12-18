"""H2O-Lightning-4B 専門 LoRA 向けのローカル教材を作り、検査し、予測を採点し、類題を作り、学習の経路へ書き出す。

ダウンロード・インストール・モデル・GPU・外部 API・サーバーを使わない（画像の分野は .venv-h2o の Pillow を使う）。
手順と制約は LORA_SYNTH.md。

  # 1) 生成（目標配分 × --scale。eval / dev はひな形ごとの固定の組数）
  .venv-h2o/bin/python scripts/make_lora_synth.py generate --out data/lora-synth/v1-small --scale 0.004
  .venv-h2o/bin/python scripts/make_lora_synth.py generate --domains ja_business,deadline --train-rows ja_business=200

  # 2) 検査（重複・正解の整合・族の分離・偏り。既存の評価セットとの重なり。eval の固定）
  .venv-h2o/bin/python scripts/make_lora_synth.py check --data data/lora-synth/v1-small --existing light \\
      --expect-eval-lock data/lora-synth/v1-small/eval_lock.json

  # 3) 予測の採点（予測は scripts/predict_lora_synth.py か、id と p の JSONL）。train の誤答・過信を書き出す
  .venv-h2o/bin/python scripts/make_lora_synth.py score --data data/lora-synth/v1-small --pred preds.jsonl \\
      --out results/lora-synth-score.json --mistakes-out data/lora-synth/v1-small/mistakes-r1.jsonl

  # 4) 類題（train の誤答・過信から。eval / dev からは作らない）
  .venv-h2o/bin/python scripts/make_lora_synth.py remedial --data data/lora-synth/v1-small \\
      --mistakes data/lora-synth/v1-small/mistakes-r1.jsonl --round 1

  # 5) 学習の経路へ書き出し（train_h2o_student.py の --train / --screens / --screens-dev / --dev-ja / --licenses）
  .venv-h2o/bin/python scripts/make_lora_synth.py export --data data/lora-synth/v1-small \\
      --out data/lora-synth/v1-small-export --with-base --compat

  # 6) dev だけを広げた版（train / eval / 元の dev は v1-small と同じ行。dev 専用の族を足す）と、その検査
  .venv-h2o/bin/python scripts/make_lora_synth.py generate --out data/lora-synth/v2-small --scale 0.004 --dev-only-pairs 3
  .venv-h2o/bin/python scripts/make_lora_synth.py devcheck --data data/lora-synth/v2-small --base data/lora-synth/v1-small

  # 参考: 近道の決定則の予測（モデルではない）。採点の配線の確認用
  .venv-h2o/bin/python scripts/make_lora_synth.py baseline --data data/lora-synth/v1-small --kind first --out preds-first.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import synth_core as core  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, "data", "lora-synth", "v1-small")


def cmd_generate(a):
    domains = [d.strip() for d in a.domains.split(",") if d.strip()] if a.domains else list(core.DOMAINS)
    for d in domains:
        if d not in core.DOMAINS:
            raise SystemExit(f"分野の名前が違う: {d}（{', '.join(core.DOMAINS)}）")
    core.load_templates(domains)
    rows = {d: int(round(core.TARGET_ROWS[d] * a.scale)) for d in domains}
    try:
        rows.update({k: v for k, v in core.parse_counts(a.train_rows).items() if k in domains})
    except ValueError as e:
        raise SystemExit(str(e))
    templates = set(a.templates.split(",")) if a.templates else None
    plan = core.plan_pairs(domains, rows, a.eval_pairs, a.dev_pairs, templates, dev_only_pairs=a.dev_only_pairs, dev_set=a.dev_set)
    args = {k: v for k, v in vars(a).items() if k != "func"}
    try:
        by_split, man, moved = core.build_dataset(a.out, plan, a.seed, replace=a.replace, args=args, check=not a.no_check)
    except FileExistsError as e:
        raise SystemExit(str(e))
    if moved:
        print(f"古い出力は {moved} に退避した")
    print(json.dumps({"rows": man["rows"], "rows_by_domain": man["rows_by_domain"], "families": man["families"],
                      "images": man["images"], "checks": man.get("checks")}, ensure_ascii=False, indent=1))
    print(f"→ {a.out}")


def cmd_check(a):
    by_split = core.load_dataset(a.data)
    rep = core.check_rows(by_split, shortcut_gain=a.shortcut_gain)
    out = {"n": rep["n"], "pairs": rep["pairs"], "errors": rep["errors"][:50], "n_errors": len(rep["errors"]),
           "warnings": rep["warnings"], "gold_pos": rep["bias"]["gold_pos"], "noul_true": rep["bias"]["noul_true"],
           "pair_longer_state": rep["bias"]["pair_longer_state"]}
    man_p = os.path.join(a.data, "manifest.json")
    if os.path.exists(man_p):
        man = json.load(open(man_p, encoding="utf-8"))
        mism = {s: (man["jsonl_sha256"].get(s), core.file_sha256(os.path.join(a.data, f"{s}.jsonl")))
                for s in by_split if man["jsonl_sha256"].get(s) != core.file_sha256(os.path.join(a.data, f"{s}.jsonl"))}
        if mism:
            out["errors"].append(f"manifest の sha256 と jsonl が違う: {sorted(mism)}")
            out["n_errors"] += 1
    if a.expect_eval_lock:
        lock = json.load(open(a.expect_eval_lock, encoding="utf-8"))
        cur = {"rows_sha256": core.rows_digest(by_split.get("eval", []), a.data),
               "images_sha256": core.images_digest(by_split.get("eval", []))}
        diff = [k for k in cur if lock.get(k) != cur[k]]
        out["eval_lock"] = {"ok": not diff, "diff": diff, "code_sha_same": lock.get("code_sha256") == core.code_sha()}
        if diff:
            out["errors"].append(f"eval が固定と違う: {diff}")
            out["n_errors"] += 1
    if a.existing != "none":
        keys = core.existing_eval_keys(heavy=a.existing == "heavy")
        ov = core.overlap_existing(by_split, keys)
        out["existing"] = {"checked": keys["sources"], "overlaps": ov[:20], "n_overlaps": len(ov)}
        if ov:
            out["n_errors"] += len(ov)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({**out, "shortcuts": rep["bias"]["shortcuts"]}, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if out["n_errors"]:
        sys.exit(1)


def cmd_score(a):
    from jevdistill import synth_score as sc

    by_split = core.load_dataset(a.data)
    for p in a.extra or ():
        by_split.setdefault("train", [])
        by_split["train"] = by_split["train"] + core.read_jsonl(p)
    preds = sc.load_predictions(a.pred)
    splits = set(a.splits.split(",")) if a.splits else None
    rep, per_row = sc.score(by_split, preds, overconf=a.overconf, splits=splits)
    mist = sc.mistakes(per_row, "train")
    res = {"pred": a.pred, "overconf": a.overconf, "report": rep, "train_mistakes": len(mist)}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    if a.mistakes_out:
        core.write_jsonl(a.mistakes_out, mist)
    brief = {s: {k: v for k, v in b.items() if not k.startswith("by_")} for s, b in rep.items()}
    print(json.dumps({"summary": brief, "train_mistakes": len(mist)}, ensure_ascii=False, indent=1))


def cmd_remedial(a):
    from jevdistill import synth_score as sc

    mist = core.read_jsonl(a.mistakes)
    out = a.out or os.path.join(a.data, f"remedial-r{a.round}")
    try:
        rows, man = sc.make_remedial(a.data, mist, out, a.seed, per_item=a.per_item, round_=a.round, max_new=a.max_new,
                                     replace=a.replace)
    except (FileExistsError, ValueError) as e:
        raise SystemExit(str(e))
    print(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"→ {out}")


def cmd_export(a):
    from jevdistill import synth_score as sc

    base = {}
    if a.with_base:
        base = {"base_text": os.path.join(ROOT, "data", "v2", "train.jsonl"),
                "base_screens": os.path.join(ROOT, "data", "screens-v3", "train.jsonl"),
                "base_screens_dev": os.path.join(ROOT, "data", "screens-v3", "dev.jsonl"),
                "base_dev_ja": os.path.join(ROOT, "data", "dev-ja", "dev_ja.jsonl")}
    try:
        man = sc.export(a.data, a.out, extra_train=a.extra_train or (), text_target=a.text_target, **base)
    except FileExistsError as e:
        raise SystemExit(str(e))
    print(json.dumps(man["files"], ensure_ascii=False, indent=1))
    if a.compat:
        holdout = []
        if a.with_base:
            holdout = [r for n in ("val.jsonl", "val_kl.jsonl") for r in core.read_jsonl(os.path.join(ROOT, "data", "v2", n))]
        comp = sc.training_compat(a.out, holdout=holdout)
        synth = [r for n in ("screens_train.jsonl", "screens_dev.jsonl", "screens_eval.jsonl", "text_train.jsonl",
                             "dev_ja.jsonl", "text_eval.jsonl")
                 for r in core.read_jsonl(os.path.join(a.out, n)) if r.get("label_source") == "rule"]
        pc = sc.prompt_compat(synth)
        res = {"training_split": comp, "prompt": {"n": pc["n"], "bad": pc["bad"][:10]}}
        with open(os.path.join(a.out, "compat.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        if pc["bad"]:
            sys.exit(1)
    print(f"→ {a.out}")


def cmd_devcheck(a):
    from jevdistill import synth_devonly as dv

    rep = dv.devcheck(a.data, a.base, min_families=a.min_families, corpora=not a.no_corpora)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if rep["errors"]:
        sys.exit(1)


def cmd_baseline(a):
    from jevdistill import synth_score as sc

    by_split = core.load_dataset(a.data)
    core.write_jsonl(a.out, sc.baseline_predictions(by_split, a.kind))
    print(f"→ {a.out}（決定則 {a.kind}。モデルの予測ではない）")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="教材を作る")
    g.add_argument("--out", default=DEFAULT_OUT)
    g.add_argument("--seed", type=int, default=20261218)
    g.add_argument("--domains", default=None, help=f"カンマ区切り（既定は全部: {','.join(core.DOMAINS)}）")
    g.add_argument("--scale", type=float, default=0.004, help="train の行数 = 目標配分 × scale（目標: "
                   + ", ".join(f"{k}={v}" for k, v in core.TARGET_ROWS.items()) + "）")
    g.add_argument("--train-rows", default=None, help="分野ごとの train の行数で上書き（例 screen=200,deadline=40）")
    g.add_argument("--templates", default=None, help="ひな形をしぼる（カンマ区切り）")
    g.add_argument("--eval-pairs", type=int, default=core.DEFAULT_EVAL_PAIRS, help="ひな形ごとの eval の組数（固定）")
    g.add_argument("--dev-pairs", type=int, default=core.DEFAULT_DEV_PAIRS, help="ひな形ごとの dev の組数")
    g.add_argument("--dev-set", choices=["v2","v3"], default="v2", help="v3 は日本語の dev 専用問題を追加")
    g.add_argument("--dev-only-pairs", type=int, default=0,
                   help="dev 専用のひな形（synth_devonly_*.py）ごとの dev の組数（既定 0 = 入れない）")
    g.add_argument("--replace", action="store_true", help="中身のある --out を <out>.old-<時刻> に退避して差し替える")
    g.add_argument("--no-check", action="store_true")
    g.set_defaults(func=cmd_generate)

    c = sub.add_parser("check", help="検査する")
    c.add_argument("--data", default=DEFAULT_OUT)
    c.add_argument("--existing", choices=("none", "light", "heavy"), default="light",
                   help="既存の評価セットとの重なり（light: screens-v3 eval/dev・ui32・dev-ja・ja15、heavy: v2 の val/val_kl/jeval も）")
    c.add_argument("--expect-eval-lock", default=None, help="eval_lock.json。eval が固定と同じかを確かめる")
    c.add_argument("--shortcut-gain", type=float, default=0.15)
    c.add_argument("--out", default=None)
    c.set_defaults(func=cmd_check)

    v = sub.add_parser("devcheck", help="dev だけを広げた版の検査（元の分割との一致・既存データとの重なり・族の数）")
    v.add_argument("--data", required=True)
    v.add_argument("--base", default=DEFAULT_OUT, help="元の版。train / eval と元の dev がこれと同じことを確かめる")
    v.add_argument("--min-families", type=int, default=25, help="image / operation の dev の独立な族の数の目標")
    v.add_argument("--no-corpora", action="store_true", help="既存の教材・評価との重なりを調べない")
    v.add_argument("--out", default=None)
    v.set_defaults(func=cmd_devcheck)

    s = sub.add_parser("score", help="予測を採点する")
    s.add_argument("--data", default=DEFAULT_OUT)
    s.add_argument("--pred", required=True)
    s.add_argument("--extra", action="append", help="類題の train.jsonl も採点に入れる（複数可）")
    s.add_argument("--splits", default=None)
    s.add_argument("--overconf", type=float, default=0.8, help="誤答でこの確率以上なら過信")
    s.add_argument("--out", default=None)
    s.add_argument("--mistakes-out", default=None, help="train の誤答・過信の一覧（類題の元）")
    s.set_defaults(func=cmd_score)

    r = sub.add_parser("remedial", help="train の誤答・過信から類題を作る")
    r.add_argument("--data", default=DEFAULT_OUT)
    r.add_argument("--mistakes", required=True)
    r.add_argument("--out", default=None)
    r.add_argument("--round", type=int, default=1)
    r.add_argument("--per-item", type=int, default=2, help="元の 1 組あたりの類題の組数")
    r.add_argument("--max-new", type=int, default=0, help="類題の組数の上限（0 で無制限）")
    r.add_argument("--seed", type=int, default=20261218)
    r.add_argument("--replace", action="store_true")
    r.set_defaults(func=cmd_remedial)

    e = sub.add_parser("export", help="学習の経路へ書き出す")
    e.add_argument("--data", default=DEFAULT_OUT)
    e.add_argument("--out", required=True)
    e.add_argument("--with-base", action="store_true", help="既存の教材（v2 train・screens-v3 train/dev・dev-ja）を先頭に連結する")
    e.add_argument("--extra-train", action="append", help="類題の train.jsonl（複数可）")
    e.add_argument("--text-target", choices=("rule_soft", "onehot", "none"), default="rule_soft")
    e.add_argument("--compat", action="store_true", help="学習側の分け方と本番 shim の問いで互換を確かめる（mlx なし）")
    e.set_defaults(func=cmd_export)

    b = sub.add_parser("baseline", help="近道の決定則の予測を書く（モデルではない）")
    b.add_argument("--data", default=DEFAULT_OUT)
    b.add_argument("--kind", choices=("first", "true", "uniform"), default="first")
    b.add_argument("--out", required=True)
    b.set_defaults(func=cmd_baseline)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
