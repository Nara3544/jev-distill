#!/usr/bin/env python3
"""（任意）教師モデルを動かして、手持ちの問に確率分布のラベルを付ける。

最初の学習には不要（SII の学習データに教師分布 train_target が入っている）。
使う場面:
  - 自分の用途の問（日本語の判断など）を足して、その分野だけ精度を上げたいとき
  - 教師を SII-Decision-27B 本体に揃えて付け直したいとき

  # まず教師が正しく動くかを JEVal 300問で確かめる（78% 前後なら OK）
  python scripts/teacher_label.py --model models/sii-27b-mlx-4bit --sanity
  # 自分の問 my_questions.jsonl（共通形式、target なしで可）にラベルを付ける
  python scripts/teacher_label.py --model models/sii-27b-mlx-4bit \
      --input my_questions.jsonl --output data/my_labeled.jsonl

途中で止めても、同じ --output で再実行すれば続きから付ける。
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jevdistill.metrics import summarize  # noqa: E402
from jevdistill.readout import load_reader  # noqa: E402
from jevdistill.schema import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()
    reader = load_reader(args.model)

    if args.sanity:
        recs = [r for r in read_jsonl(os.path.join(ROOT, "data/jeval.jsonl")) if r["type"] != "score"]
        recs = recs[::max(1, len(recs) // 300)][:300]
        t = time.time()
        preds = []
        for i in range(0, len(recs), args.batch_size):
            preds += reader.predict(recs[i:i + args.batch_size])
        kept = [(r, p["probs"]) for r, p in zip(recs, preds) if p]
        res = summarize([r for r, _ in kept], [p for _, p in kept])
        res["sec_per_question"] = (time.time() - t) / len(recs)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if res["acc"] < 0.74:
            print("注意: 正解率が低い。プロンプトの形が教師の学習時とずれている可能性が高い。")
        return

    done = set()
    if os.path.exists(args.output):
        done = {r["id"] for r in read_jsonl(args.output)}
    todo = [r for r in read_jsonl(args.input) if r["id"] not in done]
    print(f"未処理 {len(todo)} 問（済み {len(done)}）")
    t0 = time.time()
    with open(args.output, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.batch_size):
            chunk = todo[i:i + args.batch_size]
            for r, p in zip(chunk, reader.predict(chunk)):
                if p is None:
                    continue
                r = dict(r, target=p["probs"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            n = i + len(chunk)
            if n % 50 < args.batch_size:
                rate = (time.time() - t0) / n
                print(f"{n}/{len(todo)}  {rate:.2f}s/問  残り約{rate * (len(todo) - n) / 3600:.1f}時間", flush=True)


if __name__ == "__main__":
    main()
