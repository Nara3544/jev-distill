"""独立最終評価ベンチ（ib-v1）の CLI: generate / check / score / compare。CPU だけ。モデル・重みは読まない。

最終評価専用。学習・dev・best 選び・候補の選抜・類題づくりには使わない（INDEPENDENT_BENCH.md）。

  .venv-h2o/bin/python scripts/make_independent_bench.py generate                       # data/independent-bench/v1
  .venv-h2o/bin/python scripts/make_independent_bench.py check --regen --rerender \\
      --out results/independent-bench/check.json
  .venv-h2o/bin/python scripts/make_independent_bench.py score --pred results/independent-bench/pred-base.jsonl \\
      --role base --label base-8bit --out results/independent-bench/score-base.json
  .venv-h2o/bin/python scripts/make_independent_bench.py compare --base results/independent-bench/pred-base.jsonl \\
      --cand results/independent-bench/pred-final.jsonl --label final --out results/independent-bench/compare-final.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import independent_bench as ib  # noqa: E402


def _write(path, obj):
    if os.path.exists(path):
        sys.exit(f"{path} は既にある（上書きしない）")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


def _load_verified(data, expect_digest=None):
    rows, man = ib.load_bench(data)
    errs = ib.verify_manifest(data, rows, man, expect_digest)
    if errs:
        print(json.dumps({"verdict": "incomplete", "manifest_errors": errs[:20]}, ensure_ascii=False, indent=1))
        sys.exit(2)
    return rows, man


def _pred_meta(pred_path, man):
    """予測の横に置いたメタ（predict_independent_bench.py が書く）とベンチの digest の一致。"""
    mp = pred_path + ".meta.json"
    if not os.path.exists(mp):
        return {"meta": None, "warning": "予測のメタ（.meta.json）が無い。どのベンチ・モデルの予測か確かめられない"}
    with open(mp, encoding="utf-8") as fh:
        meta = json.load(fh)
    if meta.get("bench_digest") != man["digest"]:
        print(json.dumps({"verdict": "incomplete", "reason": f"{pred_path} は別の版のベンチの予測"}, ensure_ascii=False))
        sys.exit(2)
    return {"meta": meta}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", default=ib.DEFAULT_OUT)
    g.add_argument("--seed", type=int, default=ib.DEFAULT_SEED)
    g.add_argument("--replace", action="store_true", help="作り直す（旧版は <out>.old-<時刻> に退避）")
    c = sub.add_parser("check")
    c.add_argument("--data", default=ib.DEFAULT_OUT)
    c.add_argument("--no-existing", action="store_true", help="既存データとの重なりを調べない")
    c.add_argument("--rerender", action="store_true", help="画像を facts から描き直してバイト列の一致を確かめる")
    c.add_argument("--regen", action="store_true", help="一時フォルダに同じ seed で作り直し、digest の一致を確かめる")
    c.add_argument("--no-compat", action="store_true", help="本番 shim での問いの組み立てを確かめない")
    c.add_argument("--expect-digest", default=None)
    c.add_argument("--out", default=None)
    for name in ("score", "compare"):
        s = sub.add_parser(name)
        s.add_argument("--data", default=ib.DEFAULT_OUT)
        s.add_argument("--expect-digest", default=None)
        s.add_argument("--overconf", type=float, default=ib.OVERCONF)
        s.add_argument("--list-ids", action="store_true", help="誤答・退行の id も出す（文面は出さない）")
        s.add_argument("--label", default="")
        s.add_argument("--max-candidates", type=int, default=3)
        s.add_argument("--override", default=None, help="候補の上限を超えて採点する理由（台帳に残る）")
        s.add_argument("--ledger", default=ib.LEDGER)
        s.add_argument("--out", required=True)
    sub.choices["score"].add_argument("--pred", required=True)
    sub.choices["score"].add_argument("--role", choices=("base", "candidate"), default="candidate")
    sub.choices["compare"].add_argument("--base", required=True)
    sub.choices["compare"].add_argument("--cand", required=True)
    sub.choices["compare"].add_argument("--domain-tol", type=float, default=0.05)
    sub.choices["compare"].add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()

    if a.cmd == "generate":
        rows, man = ib.generate(a.out, seed=a.seed, replace=a.replace)
        print(json.dumps({"out": a.out, "rows": man["rows"], "pairs": man["pairs"], "images": man["images"],
                          "digest": man["digest"], "by_domain": man["by_domain"]}, ensure_ascii=False, indent=1))
        return
    if a.cmd == "check":
        rep = ib.full_check(a.data, existing=not a.no_existing, rerender=a.rerender, compat=not a.no_compat, regen=a.regen)
        if a.expect_digest and rep["digest"] != a.expect_digest:
            rep["n_errors"] += 1
            rep["errors"].append(f"digest が固定値と違う: {rep['digest']}")
            rep["ok"] = False
        if a.out:
            _write(a.out, rep)
        short = {k: rep[k] for k in ("ok", "n_errors", "digest") if k in rep}
        short.update({"errors": rep["errors"][:10], "warnings": rep["warnings"][:10], "stats": rep["stats"]["by_domain"],
                      "noul_true_rate": rep["bias"]["noul_true_rate"],
                      "choice_gold_position": rep["bias"]["choice_gold_position"]})
        if "existing_overlap" in rep:
            ov = rep["existing_overlap"]
            short["existing_overlap"] = {k: (len(v) if isinstance(v, list) else v) for k, v in ov.items()}
        if rep.get("compat") is not None:
            short["compat"] = {k: v for k, v in rep["compat"].items() if k != "bad"}
        if "regenerated_same" in rep:
            short["regenerated_same"] = rep["regenerated_same"]
        print(json.dumps(short, ensure_ascii=False, indent=1))
        sys.exit(0 if rep["ok"] else 1)

    rows, man = _load_verified(a.data, a.expect_digest)
    if a.cmd == "score":
        meta = _pred_meta(a.pred, man)
        preds = ib.load_predictions(a.pred)
        ib.ledger_check_and_append({"cmd": "score", "role": a.role, "label": a.label, "digest": man["digest"],
                                    "pred": os.path.relpath(os.path.abspath(a.pred), ROOT),
                                    "pred_sha256": ib.file_sha256(a.pred)},
                                   max_candidates=a.max_candidates, override=a.override, path=a.ledger)
        rep, _ = ib.score(rows, preds, a.overconf, list_ids=a.list_ids)
        rep.update({"label": a.label, "role": a.role, "digest": man["digest"], "pred": a.pred, "pred_meta": meta})
        _write(a.out, rep)
        o = rep["overall"]
        print(json.dumps({"overall": o, "by_domain": {k: {x: v[x] for x in ("acc", "pair_acc", "overconfident", "missing")}
                                                       for k, v in rep["by_domain"].items()}}, ensure_ascii=False, indent=1))
        return
    mb, mc = _pred_meta(a.base, man), _pred_meta(a.cand, man)
    bp, cp = ib.load_predictions(a.base), ib.load_predictions(a.cand)
    for role, p in (("base", a.base), ("candidate", a.cand)):
        ib.ledger_check_and_append({"cmd": "compare", "role": role, "label": a.label if role == "candidate" else "",
                                    "digest": man["digest"], "pred": os.path.relpath(os.path.abspath(p), ROOT),
                                    "pred_sha256": ib.file_sha256(p)},
                                   max_candidates=a.max_candidates, override=a.override, path=a.ledger)
    rep = ib.compare(rows, bp, cp, a.overconf, a.domain_tol, a.alpha, list_ids=a.list_ids)
    rep.update({"label": a.label, "digest": man["digest"], "base_pred": a.base, "cand_pred": a.cand,
                "base_meta": mb, "cand_meta": mc})
    _write(a.out, rep)
    print(json.dumps({k: rep[k] for k in ("verdict", "reasons", "incomplete", "rows", "pairs", "overconfident")},
                     ensure_ascii=False, indent=1))
    sys.exit({"pass": 0, "reject": 1, "incomplete": 2}[rep["verdict"]])


if __name__ == "__main__":
    main()
