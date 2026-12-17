"""H2O（元の 8bit、または LoRA の生徒）を、文字・日本語・画像の対照ペアで評価し、採用してよいかを判定する。.venv-h2o で動かす。

    # 元の H2O（基準）
    .venv-h2o/bin/python scripts/eval_h2o_student.py --name base
    # 生徒（アダプタ）。基準と比べて採用の可否を出す
    .venv-h2o/bin/python scripts/eval_h2o_student.py --name s1 --adapter runs/h2o-student/s1/best --compare results/h2o-eval-base.json

評価に使うもの（学習には使わない）: data/val.jsonl（正解）、data/val_kl.jsonl（教師分布つき）、data/jeval.jsonl（評価専用）、
http_bench.py の日本語15問、data/screens/eval.jsonl（画像の対照ペア。未見のひな形・書体を含む）。
結果: results/h2o-eval-<name>.json（--compare を付けると gate も入る）。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import h2o_eval  # noqa: E402
from jevdistill.memory import FootprintMeter  # noqa: E402


def read_jsonl(path, limit=None, seed=0):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if limit and len(rows) > limit:
        rng = random.Random(seed)
        rows = rng.sample(rows, limit)
    return rows


def ja_rows():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from http_bench import JA_ITEMS

    rows = []
    for name, state, q, gold in JA_ITEMS:
        if q["type"] == "noul":
            g = [1.0, 0.0] if gold else [0.0, 1.0]
        elif q["type"] == "score":
            g = [0.0] * len(q["criteria"])
            g[int(gold)] = 1.0
        else:
            g = [1.0 if k == gold else 0.0 for k in q["criteria"]]
        rows.append({"id": name, "state": state, "q": q, "type": q["type"], "gold": g, "source": "ja15"})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "h2o-lightning-4b-8bit"))
    ap.add_argument("--adapter", default=None, help="LoRA のフォルダ（adapter_config.json と adapters.safetensors）")
    ap.add_argument("--sets", default="ja,screens,val,val_kl,jeval")
    ap.add_argument("--limit", type=int, default=300, help="文字の各セットから無作為に取る数（0 で全部）")
    ap.add_argument("--screens", default=os.path.join(ROOT, "data", "screens", "eval.jsonl"))
    ap.add_argument("--max-tokens", type=int, default=4096, help="これより長い問いは数えずに飛ばす（件数は記録）")
    ap.add_argument("--no-blind", action="store_true", help="画像を無地にした対照を省く")
    ap.add_argument("--compare", default=None, help="基準の結果 JSON。採用の判定を付ける")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from jevdistill.h2o_student import H2OStudent

    meter = FootprintMeter().start()
    st = H2OStudent(a.model)
    if a.adapter:
        st.load_adapters(a.adapter)
    res = {"name": a.name, "model": os.path.relpath(a.model, ROOT), "adapter": a.adapter, "load_seconds": st.load_seconds,
           "readout": "one-way, label rows fp32, serve_config temperatures", "limit": a.limit}
    all_recs = []
    for s in a.sets.split(","):
        s = s.strip()
        if s == "ja":
            rows = ja_rows()
        elif s == "screens":
            if not os.path.exists(a.screens):
                print(f"skip screens: {a.screens} がない（scripts/make_screen_pairs.py で作る）")
                continue
            rows = read_jsonl(a.screens)
        else:
            rows = read_jsonl(os.path.join(ROOT, "data", f"{s}.jsonl"), a.limit or None)
        print(f"[{s}] {len(rows)} 問", flush=True)
        if a.no_blind:
            recs = h2o_eval.run(st, rows, max_tokens=a.max_tokens, log_every=100)
        else:
            # Each evaluation set starts with controls constructed in this
            # process, never a stale same-size file from an earlier run.
            with tempfile.TemporaryDirectory(prefix="jev-distill-blind-") as blank:
                recs = h2o_eval.run(st, rows, max_tokens=a.max_tokens, blank_dir=blank, log_every=100)
        res[s] = h2o_eval.summarize_images(recs) if s == "screens" else h2o_eval.summarize(recs)
        all_recs += recs
        print(json.dumps({k: v for k, v in res[s].items() if k not in ("by_source",)}, ensure_ascii=False)[:600], flush=True)
    res["latency_all"] = h2o_eval.summarize(all_recs)["latency_ms"]
    res["memory"] = meter.stop()
    if a.compare:
        res["gate"] = h2o_eval.gate(json.load(open(a.compare, encoding="utf-8")), res)
        print(json.dumps(res["gate"], ensure_ascii=False, indent=1))
    out = a.out or os.path.join(ROOT, "results", f"h2o-eval-{a.name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("保存:", out)


if __name__ == "__main__":
    main()
