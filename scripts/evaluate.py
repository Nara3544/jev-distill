#!/usr/bin/env python3
"""モデルを JEVal（または任意の JSONL）で評価し、温度合わせもする。

  # 本命: エンコーダ型（LLMではない）
  python scripts/evaluate.py --backend encoder --model runs/enc-base --name enc-base --fit-temperature
  # 比較用: LLM方式の生徒（LoRA アダプタつき）
  python scripts/evaluate.py --model Qwen/Qwen3.5-4B --adapter runs/student-4b --name student-4b
  # 常駐用に量子化したもの
  python scripts/evaluate.py --model runs/student-4b-q4 --name student-4b-q4
  # 比較用に元モデルや教師
  python scripts/evaluate.py --model Qwen/Qwen3.5-4B --name base-4b --limit 1000

--fit-temperature を付けると val.jsonl で温度を求め、calibration.json に保存してから評価する。
結果は results/<name>.json に、問ごとの確率は results/<name>.preds.jsonl に残る。
"""
import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jevdistill.memory import FootprintMeter  # noqa: E402
from jevdistill.metrics import apply_temperature, fit_temperature, summarize  # noqa: E402
from jevdistill.schema import read_jsonl, write_jsonl  # noqa: E402


def accel_reset(backend):
    """GPU 側の最大値を区切る。失敗は握りつぶさず文字列で返す。"""
    try:
        if backend == "llm":
            import mlx.core as mx
            (getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory)()
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def accel_memory(backend):
    """GPU 側の補助の値（GB）。主の指標は phys_footprint（jevdistill/memory.py）。

    llm: MLX の Metal 割り当ての最大値（区切ってから）。
    encoder: torch の MPS には最大値を返す口がないので、測り終えた時点の割り当て量を
             「現在値」として別の名前で記録する（最大値として扱わない）。
    """
    try:
        if backend == "llm":
            import mlx.core as mx
            peak = (getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory)()
            return {"mlx_peak_memory_gb": peak / 1e9}
        import torch
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
            return {"mps_driver_allocated_end_gb": torch.mps.driver_allocated_memory() / 1e9,
                    "mps_current_allocated_end_gb": torch.mps.current_allocated_memory() / 1e9}
        return {}
    except Exception as e:  # noqa: BLE001
        return {"accel_memory_error": f"{type(e).__name__}: {e}"}


def run(reader, recs, bs):
    preds, lat = [], []
    for i in range(0, len(recs), bs):
        chunk = recs[i:i + bs]
        t = time.perf_counter()
        preds += reader.predict(chunk)
        lat.append((time.perf_counter() - t) / len(chunk))
        if (i // bs) % 50 == 0:
            print(f"  {i + len(chunk)}/{len(recs)}", flush=True)
    return preds, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["encoder", "llm"], default="encoder")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data/jeval.jsonl"))
    ap.add_argument("--val", default=os.path.join(ROOT, "data/val.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=1, help="1にすると1問ごとの遅延が測れる")
    ap.add_argument("--fit-temperature", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()

    if args.backend == "encoder":
        from jevdistill.encoder_model import EncoderPredictor
        reader = EncoderPredictor(args.model)
    else:
        from jevdistill.readout import load_reader
        reader = load_reader(args.model, args.adapter, args.max_tokens)
    cal_dir = args.adapter or args.model
    T = 1.0
    cal_file = os.path.join(cal_dir, "calibration.json") if os.path.isdir(cal_dir) else None
    if args.fit_temperature:
        val = [r for r in read_jsonl(args.val) if r.get("gold") and r["type"] != "score"][:2000]
        print(f"温度合わせ: val {len(val)} 問")
        vp, _ = run(reader, val, 8)
        pairs = [(p["logprobs"], r["gold"]) for p, r in zip(vp, val) if p]
        T = fit_temperature([a for a, _ in pairs], [b for _, b in pairs])
        print("温度 =", T)
        if cal_file:
            json.dump({"temperature": T}, open(cal_file, "w"))
    elif cal_file and os.path.exists(cal_file):
        T = json.load(open(cal_file))["temperature"]

    recs = list(read_jsonl(args.data))
    if args.limit:
        recs = recs[: args.limit]
    accel_err = accel_reset(args.backend)
    meter = FootprintMeter().start()
    preds, lat = run(reader, recs, args.batch_size)
    mem = meter.stop()
    mem.update(accel_memory(args.backend))
    if accel_err:
        mem["accel_reset_error"] = accel_err
    kept = [(r, p) for r, p in zip(recs, preds) if p]
    # 速さを入力の種類ごとに（毎回ちがう入力。batch_size=1 のときだけ意味がある）
    lat_buckets = {}
    if args.batch_size == 1 and hasattr(reader, "tok"):
        import re as _re
        cjk = _re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
        for r, l in zip(recs, lat):
            n = len(reader.tok.encode(r.get("state", ""), add_special_tokens=False))
            keys = ["short_lt256tok" if n < 256 else ("long_ge1024tok" if n >= 1024 else "mid_256_1023tok")]
            keys.append("zh_or_ja" if cjk.search(r.get("state", "") + r.get("question", "")) else "latin")
            for k in keys:
                lat_buckets.setdefault(k, []).append(l)
        lat_buckets = {k: {"n": len(v), "p50_ms": 1000 * statistics.median(v),
                           "p95_ms": 1000 * sorted(v)[int(0.95 * (len(v) - 1))]} for k, v in lat_buckets.items()}
    by_source = {}
    for r, p in kept:
        by_source.setdefault(r.get("source"), []).append((r, p))
    probs = [apply_temperature(p["logprobs"], T) for _, p in kept]
    res = summarize([r for r, _ in kept], probs)
    res.update({
        "name": args.name, "model": args.model, "adapter": args.adapter, "temperature": T,
        "n_total": len(recs), "n_too_long": len(recs) - len(kept),
        "latency_ms_p50": 1000 * statistics.median(lat),
        "latency_ms_p95": 1000 * sorted(lat)[int(0.95 * (len(lat) - 1))],
        # 常駐メモリの比較はこの値で行う（プロセスの phys_footprint の最大値）
        "peak_memory_gb": mem.get("phys_footprint_peak_gb"),
        "memory": mem,
        "latency_by_bucket": lat_buckets,
        "by_source": {str(k): summarize([r for r, _ in v], [apply_temperature(p["logprobs"], T) for _, p in v])
                      for k, v in sorted(by_source.items(), key=lambda kv: str(kv[0]))},
        "backend": args.backend,
        "batch_size": args.batch_size,
    })
    os.makedirs(args.results_dir, exist_ok=True)
    json.dump(res, open(os.path.join(args.results_dir, f"{args.name}.json"), "w"), indent=2, ensure_ascii=False)
    write_jsonl(os.path.join(args.results_dir, f"{args.name}.preds.jsonl"),
                ({"id": r["id"], "probs": p} for (r, _), p in zip(kept, probs)))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
