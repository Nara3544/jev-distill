"""Compare fresh versus no decoder cache for single-pass 8-bit H2O decisions.

Uses existing local weights only. Keep serving and training unchanged.
Run --mode paired first; use baseline and no_cache in separate processes
for memory comparisons. Smaller/larger or quantized weights are not compared.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import platform
import statistics
import struct
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BOUNDARIES = (1, 8, 9, 255, 256, 257, 511, 512, 513, 1024, 2048, 4096)


@contextmanager
def disable_one_shot_cache(lm, enabled):
    """Override only one instance, only inside an independent single-threaded probe."""
    if not enabled:
        yield
        return
    if "make_cache" in vars(lm):
        raise ValueError("unexpected instance override for make_cache")
    # Direct attribute manipulation, not nn.Module parameters or a class monkeypatch.
    object.__setattr__(lm, "make_cache", lambda: None)
    try:
        yield
    finally:
        object.__delattr__(lm, "make_cache")


def boundary_inputs(student, mx, lengths=BOUNDARIES):
    """Neutral text token sequences for the backend's length corner cases."""
    ids = student.encode("検証 sample screen. ")
    if not ids:
        raise ValueError("tokenizer returned an empty boundary marker")
    active = tuple(student.label_ids.values())[:2]
    if len(active) != 2:
        raise ValueError("expected at least two label tokens")
    for n in lengths:
        if n < 1:
            raise ValueError("invalid boundary length")
        yield {
            "ids": list(itertools.islice(itertools.cycle(ids), n)),
            "pixel_values": None,
            "label_tok": mx.array(active, dtype=mx.int32),
            "T": student.prompt.temperature_for("choice", False),
        }


def compare_exact(base, cand):
    if len(base) != len(cand) or not base:
        raise ValueError("outputs are missing or have different shapes")
    if not all(math.isfinite(x) for x in [*base, *cand]):
        raise ValueError("a prediction is not finite")
    # Compare the float32 representation (including signed zero), not just argmax.
    return struct.pack(f"<{len(base)}f", *base) == struct.pack(f"<{len(cand)}f", *cand)


def timed_prediction(student, prep, mode, mx):
    start = time.perf_counter_ns()
    with disable_one_shot_cache(student.lm, mode == "no_cache"):
        logits = student.label_logits(prep, use_vision_cache=False)
        probs = mx.softmax(logits / prep["T"])
        mx.eval(logits, probs)
        result = logits.tolist(), probs.tolist()
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    return result, elapsed_ms


def stats(xs):
    if not xs:
        return None
    ordered = sorted(xs)
    return {
        "n": len(xs),
        "p50_ms": statistics.median(xs),
        "p95_ms": ordered[math.ceil(.95 * len(xs)) - 1],
    }


def validate_model_args(p, a):
    if not (a.model / "config.json").is_file():
        p.error("--model requires an existing local model directory")
    if not a.data.is_file() or min(a.limit, a.repeats, a.max_tokens) < 1:
        p.error("--data must be a local JSONL; --limit/--repeats/--max-tokens positive")
    cfg = json.loads((a.model / "config.json").read_text(encoding="utf-8"))
    quant = cfg.get("quantization") or {}
    if cfg.get("model_type") != "qwen3_5" or quant.get("bits") != 8:
        p.error("expected a Qwen3.5 8-bit checkpoint")
    configs = (quant, cfg.get("quantization_config") or quant)
    if any(q.get("bits", 8) != 8 or any(isinstance(v, dict) and v.get("bits", 8) != 8 for v in q.values())
           for q in configs):
        p.error("per-layer non-8-bit override found")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--mode", choices=("paired", "baseline", "no_cache"), default="paired")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--boundaries", action="store_true")
    args = p.parse_args()
    validate_model_args(p, args)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if importlib.metadata.version("mlx-vlm") != "0.7.12":
        p.error("this probe is restricted to the reviewed mlx-vlm 0.7.12 implementation")
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5.language import LanguageModel, Qwen3_5Model
    from jevdistill.h2o_student import H2OStudent
    from jevdistill.memory import FootprintMeter

    with args.data.open(encoding="utf-8") as f:
        rows = list(itertools.islice((json.loads(l) for l in f if l.strip()), args.limit))
    if not rows:
        p.error("--data has no rows")
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        p.error("measuring the target path requires a default Metal GPU")
    student = H2OStudent(str(args.model.resolve()))
    if type(student.lm) is not LanguageModel or type(student.lm.model) is not Qwen3_5Model or student.model.training:
        p.error("expected exact Qwen3.5 LanguageModel in eval mode")

    trials = {m: {k: [] for k in ("text", "image", "boundary")} for m in ("baseline", "no_cache")}
    skipped, checked = set(), 0
    result_hash = sha256()

    def prep_rows():
        for row in rows:
            v = student.prepare(row)
            yield v, "image" if row.get("images") else "text"
        if args.boundaries:
            for v in boundary_inputs(student, mx):
                yield v, "boundary"

    for k in range(args.repeats + 1):
        if k == 1:
            mx.reset_peak_memory()
            meter = FootprintMeter().start()
        for i, (prep, bucket) in enumerate(prep_rows()):
            # Context guard is evaluated before building the language computation graph.
            if not 1 <= len(prep["ids"]) <= args.max_tokens:
                skipped.add(i)
                continue
            if args.mode == "paired":
                order = ("baseline", "no_cache") if (k + i) % 2 else ("no_cache", "baseline")
            else:
                order = (args.mode,)
            result = {mode: timed_prediction(student, prep, mode, mx) for mode in order}
            first = result[order[0]][0]
            second = result[order[-1]][0]
            try:
                equal = all(compare_exact(a, b) for a, b in zip(first, second))
            except ValueError as exc:
                raise SystemExit(f"invalid readout: row {i}, repeat {k} ({exc}); do not use no-cache") from None
            if not equal:
                raise SystemExit(f"logits or probabilities differ: row {i}, repeat {k}; do not use no-cache")
            if k > 0:
                for mode in order:
                    trials[mode][bucket].append(result[mode][1])
                checked += 1
                for x in first:
                    result_hash.update(struct.pack(f"<I{len(x)}f", len(x), *x))
    if not checked:
        p.error("no rows passed the token budget")
    memory = meter.stop()
    memory.update(mlx_peak_bytes=mx.get_peak_memory(), mlx_active_bytes=mx.get_active_memory(),
                  mlx_cache_bytes=mx.get_cache_memory())
    print(json.dumps({
        "platform": platform.platform(),
        "model_config_sha256": sha256((args.model / "config.json").read_bytes()).hexdigest(),
        "prepared_row_limit": args.limit,
        "max_tokens": args.max_tokens,
        "boundaries": args.boundaries,
        "mlx": importlib.metadata.version("mlx"),
        "mlx_vlm": "0.7.12",
        "mode": args.mode,
        "outputs_sha256": result_hash.hexdigest(),
        "paired_exact": args.mode == "paired",
        "scored_row_repeats": checked,
        "skipped_rows": len(skipped),
        "memory_scope": "process includes all tested modes; compare memory in separate baseline/no_cache processes",
        "memory": memory,
        "forward_only": {m: {kind: stats(xs) for kind, xs in values.items()} for m, values in trials.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
