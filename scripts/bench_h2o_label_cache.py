"""Paired exact-output A/B for the experimental H2O eval-only label cache.

Use an existing local H2O model and JSONL of representative texts/images.
No remote inference and no weight downloads. A report evaluates repeated
short decisions; it is not an HTTP, training, or cold-start benchmark.

  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/bench_h2o_label_cache.py \
    --model models/h2o-lightning-4b-8bit --data data/val.jsonl --limit 100
"""
from __future__ import annotations

import argparse
import importlib.metadata
import itertools
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def timed_predict(student, prep, enabled):
    t = time.perf_counter_ns()
    p = student.predict(prep, use_label_cache=enabled)
    return p, (time.perf_counter_ns() - t) / 1e6


def stats(rows):
    if not rows:
        return None
    s = sorted(rows)
    return {"n": len(rows), "p50_ms": statistics.median(rows), "p95_ms": s[math.ceil(.95 * len(s)) - 1]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=4096)
    args = p.parse_args()
    if min(args.limit, args.repeats, args.max_tokens) <= 0:
        p.error("--limit, --repeats, and --max-tokens must be positive")
    if not (args.model / "config.json").is_file():
        p.error("--model must be an existing local model directory")
    if args.adapter and not (args.adapter / "adapters.safetensors").is_file():
        p.error("--adapter must be an existing local adapter directory")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

    from jevdistill.h2o_student import H2OStudent

    with args.data.open(encoding="utf-8") as f:
        rows = list(itertools.islice((json.loads(line) for line in f if line.strip()), args.limit))
    if not rows:
        p.error("--data has no rows")
    st = H2OStudent(str(args.model.resolve()))
    if args.adapter:
        st.load_adapters(str(args.adapter.resolve()))
    trials = {False: {"text": [], "image": []}, True: {"text": [], "image": []}}
    ineligible, skipped = set(), set()
    for k in range(args.repeats + 1):
        for i, row in enumerate(rows):
            prep = st.prepare(row)  # same decoded input; outside forward-only stopwatch
            if prep["n_tokens"] > args.max_tokens:
                skipped.add(i)
                continue
            order = (False, True) if (k + i) % 2 else (True, False)
            result = {mode: timed_predict(st, prep, mode) for mode in order}
            left, right = result[False][0], result[True][0]
            if not left or not all(math.isfinite(v) for v in left + right) or left != right:
                raise SystemExit(f"probabilities differ or invalid on row {i}, repeat {k}; do not enable cache")
            n = len(prep["label_ids"])
            if st._label_cache is None or n not in st._label_cache[2] or st._label_cache[2][n][0] != prep["label_ids"]:
                ineligible.add(i)
            if k > 0:
                bucket = "image" if row.get("images") else "text"
                for mode in order:
                    trials[mode][bucket].append(result[mode][1])
    if len(ineligible) + len(skipped) == len(rows):
        raise SystemExit("no eligible inputs; choose quantized H2O rows within limits and with up to 8 options")
    print(json.dumps({
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mlx": importlib.metadata.version("mlx"),
        "mlx_vlm": importlib.metadata.version("mlx-vlm"),
        "rows": len(rows),
        "cache_bypass_rows": len(ineligible),
        "skipped_long_rows": len(skipped),
        "max_tokens": args.max_tokens,
        "warmup_repeats": 1,
        "timed_repeats": args.repeats,
        "probabilities_exact": True,
        "forward_only": {
            "baseline": {typ: stats(xs) for typ, xs in trials[False].items()},
            "cached": {typ: stats(xs) for typ, xs in trials[True].items()},
        },
        "cache_payload_bytes": sum(r[1].nbytes for r in st._label_cache[2].values()),
    }, indent=2))


if __name__ == "__main__":
    main()
