"""元データごとに、元の H2O（8bit one-way）と SII 教師分布（train_target）のどちらが正解に近いかを比べ、
蒸留で教師に寄せてよい元データ（教師の方が強いもの）を選ぶ。.venv-h2o。

同じ問い（data/train.jsonl から元データごとに --per-source 問）で、H2O の確率と教師の確率を正解と比べる。
教師が H2O より明らかに強い元データだけを train_h2o_student.py の --sources に渡す（H2O が強い所を教師に寄せると下がるため）。

    .venv-h2o/bin/python scripts/compare_sources_h2o.py --per-source 60
結果: results/h2o-vs-teacher-by-source.json（recommended_sources を含む）
"""
import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=60)
    ap.add_argument("--margin", type=float, default=0.03, help="教師の正答率がこれ以上 H2O を上回る元データを選ぶ")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train", default=os.path.join(ROOT, "data", "v2", "train.jsonl"))
    ap.add_argument("--holdout", default=",".join(os.path.join(ROOT, "data", f) for f in
                                                  ("v2/val.jsonl", "v2/val_kl.jsonl", "dev-ja/dev_ja.jsonl")))
    ap.add_argument("--split-seed", type=int, default=0, help="train_h2o_student.py の --seed（dev / replay と同じ分け方）")
    ap.add_argument("--dev-text-n", type=int, default=200)
    ap.add_argument("--replay-n", type=int, default=1500)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "h2o-vs-teacher-by-source.json"))
    a = ap.parse_args()

    from jevdistill import h2o_eval
    from jevdistill.h2o_student import H2OStudent

    from jevdistill.grouping import split_training

    rd = lambda f: [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]  # noqa: E731
    holdout = [x for f in a.holdout.split(",") if f and os.path.exists(f) for x in rd(f)]
    # 学習と同じ分け方の teacher の行だけから選ぶ（dev / replay / 評価は使わない）。教師の保留（#11）の前の行で比べる。
    lic = json.load(open(os.path.join(ROOT, "licenses.json"), encoding="utf-8"))["sources"]
    train_rows = [r for r in rd(a.train) if (lic.get(r.get("source")) or {}).get("tier") == "ok"]  # 学習と同じく ok だけ
    sp = split_training(train_rows, [], dev_text_n=a.dev_text_n, replay_n=a.replay_n, dev_image_pairs=0,
                        seed=a.split_seed, holdout=holdout)
    rows = sp["teacher"]
    by = defaultdict(list)
    for r in rows:
        if r.get("target") is not None and r.get("gold") is not None:
            by[r["source"]].append(r)
    rng = random.Random(a.seed)
    sample = []
    for s, v in sorted(by.items()):
        sample += rng.sample(v, min(a.per_source, len(v)))
    st = H2OStudent()
    recs = h2o_eval.run(st, sample, max_tokens=a.max_tokens, log_every=100)
    am = lambda p: max(range(len(p)), key=p.__getitem__)  # noqa: E731
    res = {}
    for s in sorted(by):
        rs = [r for r in recs if "p" in r and r["row"]["source"] == s]
        if not rs:
            continue
        g = [r["row"]["gold"] for r in rs]
        hp = [r["p"] for r in rs]
        tp = [r["row"]["target"] for r in rs]
        acc = lambda ps: sum(am(p) == am(gg) for p, gg in zip(ps, g)) / len(g)  # noqa: E731
        nll = lambda ps: -sum(math.log(max(sum(x * y for x, y in zip(p, gg)), 1e-12)) for p, gg in zip(ps, g)) / len(g)  # noqa: E731
        res[s] = {"n": len(rs), "h2o_acc": acc(hp), "teacher_acc": acc(tp), "h2o_nll": nll(hp), "teacher_nll": nll(tp),
                  "agree": sum(am(x) == am(y) for x, y in zip(hp, tp)) / len(rs)}
    rec = [s for s, v in res.items() if v["teacher_acc"] - v["h2o_acc"] >= a.margin]
    out = {"per_source": a.per_source, "margin": a.margin, "by_source": res, "recommended_sources": rec,
           "note": "teacher = SII の train_target（Qwen3.8-27B 由来）。H2O = models/h2o-lightning-4b-8bit one-way"}
    path = a.out
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for s, v in res.items():
        print(f"{s:16s} n={v['n']:3d}  H2O {v['h2o_acc']:.3f}  教師 {v['teacher_acc']:.3f}  一致 {v['agree']:.2f}")
    print("教師に寄せる元データ:", ",".join(rec) or "（なし）")
    print("保存:", path)


if __name__ == "__main__":
    main()
