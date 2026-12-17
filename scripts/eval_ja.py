#!/usr/bin/env python3
"""日本語の判断15問（http_bench.py の JA_ITEMS。評価専用）で、エンコーダ型の正解数と1問ごとの速さを測る。

  python scripts/eval_ja.py --model runs/enc-base/best --name enc-base

http_bench.py と同じ問だが、HTTP を通さずプロセス内で測る（HTTP の往復は含まない）。
各問を --repeats 回ずつ測るが、同じ入力の繰り返しになるので p50 は参考値。1回目（初回）も別に残す。
結果は results/<name>.ja.json。
"""
import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from http_bench import JA_ITEMS  # noqa: E402
from jevdistill.convert import jeval_row  # noqa: E402
from jevdistill.metrics import apply_temperature  # noqa: E402


def to_rec(i, state, q, answer):
    label = {True: 1, False: 0}.get(answer, answer) if isinstance(answer, bool) else answer
    row = {"id": f"ja-{i}", "source": "ja15", "state": state, "question_type": q["type"],
           "questions_json": json.dumps({"q": q}, ensure_ascii=False), "label_json": json.dumps(label)}
    return jeval_row(row, i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()
    from jevdistill.encoder_model import EncoderPredictor
    reader = EncoderPredictor(args.model)
    cal = os.path.join(args.model, "calibration.json")
    T = json.load(open(cal))["temperature"] if os.path.exists(cal) else 1.0
    reader.predict([to_rec(0, *JA_ITEMS[0][1:])])  # 準備運転
    items, first, rep = [], [], []
    correct = 0
    for i, (tag, state, q, ans) in enumerate(JA_ITEMS):
        rec = to_rec(i, state, q, ans)
        times = []
        for _ in range(args.repeats):
            t = time.perf_counter()
            p = reader.predict([rec])[0]
            times.append(time.perf_counter() - t)
        first.append(times[0])
        rep += times[1:]
        probs = apply_temperature(p["logprobs"], T)
        ok = probs.index(max(probs)) == rec["gold"].index(1.0)  # http_bench.judge と同じく最上位で判定
        correct += ok
        items.append({"tag": tag, "type": rec["type"], "ok": bool(ok), "probs": [round(x, 4) for x in probs],
                      "first_ms": round(1000 * times[0], 1)})
    res = {"name": args.name, "model": args.model, "temperature": T, "correct": correct, "n": len(JA_ITEMS),
           "first_call_ms_p50": 1000 * statistics.median(first), "first_call_ms_max": 1000 * max(first),
           "repeat_ms_p50_reference": 1000 * statistics.median(rep) if rep else None,
           "note": "判定は http_bench.judge と同じ（noul は true>=0.5、choice/score は最上位）。HTTP 往復は含まない",
           "items": items}
    os.makedirs(args.results_dir, exist_ok=True)
    json.dump(res, open(os.path.join(args.results_dir, f"{args.name}.ja.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
