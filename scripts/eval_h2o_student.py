"""H2O（元の 8bit、または LoRA の生徒）を、文字・日本語・画像の対照ペアで評価し、採用してよいかを判定する。.venv-h2o で動かす。

    # 元の H2O（基準）
    .venv-h2o/bin/python scripts/eval_h2o_student.py --name base
    # 生徒（アダプタ）。基準と比べて採用の可否を出す
    .venv-h2o/bin/python scripts/eval_h2o_student.py --name s1 --adapter runs/h2o-student/s1/best --compare results/h2o-eval-base.json

評価に使うもの（学習には使わない）: data/val.jsonl（正解）、data/val_kl.jsonl（教師分布つき）、data/jeval.jsonl（評価専用）、
http_bench.py の日本語15問、data/screens/eval.jsonl（画像の対照ペア。未見のひな形・書体を含む）。
結果: results/h2o-eval-<name>.json（--compare を付けると gate も入る）。

補助テスト ui32（Issue #11 追記、scripts/make_ui32.py で作る 16 画面 32 問）は --sets に ui32 を書いたときだけ使う。
指定したのにファイルが無い・manifest と合わない・設計が崩れているときは、飛ばさずに止まる。
基準と候補の両方で指定すると、gate に ui32 の判定が入り、gate_ui32 に ui32 だけのふるいの結果が別に入る
（ふるいの pass は本評価の代わりにならない）。白紙の対照は ui32 では作らない（設計で文字だけの近道を無効にしている）。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import comparison, h2o_eval, ui32  # noqa: E402
from jevdistill.memory import FootprintMeter  # noqa: E402


def read_jsonl(path, limit=None, seed=comparison.SAMPLE_SEED):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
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
    ap.add_argument("--image-only-adapter", action="store_true", help="画像のある入力だけ --adapter を使う")
    ap.add_argument("--sets", default="ja,screens,val,val_kl,jeval")
    ap.add_argument("--limit", type=int, default=300, help="文字の各セットから無作為に取る数（0 で全部）")
    ap.add_argument("--screens", default=os.path.join(ROOT, "data", "screens-v3", "eval.jsonl"))
    ap.add_argument("--ui32", default=os.path.join(ROOT, "data", "ui32", "eval.jsonl"),
                    help="ui32 の行（--sets に ui32 を含めたときだけ読む）")
    ap.add_argument("--max-tokens", type=int, default=4096, help="これより長い問いは数えずに飛ばす（件数は記録）")
    ap.add_argument("--repeat-cache-mib", type=int, default=0, help="同一画像の凍結特徴を再利用する上限。0なら無効")
    ap.add_argument("--no-blind", action="store_true", help="画像を無地にした対照を省く")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "v2"))
    ap.add_argument("--compare", default=None, help="基準の結果 JSON。採用の判定を付ける")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.image_only_adapter and not a.adapter:
        ap.error("--image-only-adapter には --adapter が必要です")
    if a.repeat_cache_mib < 0 or a.limit < 0:
        ap.error("--repeat-cache-mib と --limit は 0 以上")
    sets = [s.strip() for s in a.sets.split(",") if s.strip()]
    if len(set(sets)) != len(sets):
        ap.error("--sets に同じセットが2回ある")
    ui32_rows = None
    if ui32.SET in sets:
        try:
            ui32_rows = ui32.load(a.ui32)  # モデルを読む前に確かめる
        except ValueError as exc:
            ap.error(str(exc))

    from jevdistill.h2o_student import H2OStudent

    meter = FootprintMeter().start()
    st = H2OStudent(a.model)
    if a.adapter:
        st.load_adapters(a.adapter)
    st.configure_cache(256, a.repeat_cache_mib << 20)
    res = {"repeat_cache_mib": a.repeat_cache_mib, "name": a.name, "model": os.path.relpath(a.model, ROOT), "adapter": a.adapter, "load_seconds": st.load_seconds,
           "readout": "one-way, label rows fp32, serve_config temperatures", "limit": a.limit}
    res["manifest"] = comparison.manifest(a, st)
    predictor = st
    if a.image_only_adapter:
        from jevdistill.image_route import ImageRoute
        predictor = ImageRoute(st)
        res["adapter_scope"] = "images"
        res["manifest"]["adapter"] = comparison.digest(["images", res["manifest"]["adapter"]])
    blank = os.path.join(ROOT, "runs", "h2o-eval-cache")
    all_recs = []
    for s in sets:
        if s == "ja":
            rows = ja_rows()
        elif s == "screens":
            if not os.path.exists(a.screens):
                print(f"skip screens: {a.screens} がない（scripts/make_screen_pairs.py で作る）")
                continue
            rows = read_jsonl(a.screens)
        elif s == ui32.SET:
            rows = ui32_rows
        else:
            rows = read_jsonl(os.path.join(a.data_dir, f"{s}.jsonl"), a.limit or None)
        print(f"[{s}] {len(rows)} 問", flush=True)
        if rows:
            h2o_eval.run(predictor, rows[:1], max_tokens=a.max_tokens)
            st.configure_cache(256, a.repeat_cache_mib << 20)
        blind = None if a.no_blind or s == ui32.SET else blank
        recs = h2o_eval.run(predictor, rows, max_tokens=a.max_tokens, blank_dir=blind, log_every=100, repeat_cache=bool(a.repeat_cache_mib))
        if s == "screens":
            res[s] = h2o_eval.summarize_images(recs)
        elif s == ui32.SET:
            res[s] = ui32.summarize(ui32.items_from_recs(recs))
        else:
            res[s] = h2o_eval.summarize(recs)
        res["manifest"]["sets"][s] = comparison.records(recs)
        all_recs += recs
        print(json.dumps({k: v for k, v in res[s].items() if k not in ("by_source",)}, ensure_ascii=False)[:600], flush=True)
    res["latency_all"] = h2o_eval.summarize(all_recs)["latency_ms"]
    res["memory"] = meter.stop()
    if a.compare:
        with open(a.compare, encoding="utf-8") as f:
            base = json.load(f)
        res["gate"] = comparison.gate(base, res)
        if ui32.SET in sets:
            res["gate_ui32"] = comparison.gate_ui32(base, res)
            print(json.dumps({"gate_ui32": res["gate_ui32"]}, ensure_ascii=False, indent=1))
        print(json.dumps(res["gate"], ensure_ascii=False, indent=1))
    out = a.out or os.path.join(ROOT, "results", f"h2o-eval-{a.name}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("保存:", out)


if __name__ == "__main__":
    main()
