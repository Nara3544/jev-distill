"""施策 2（推論限定の画像 LoRA 融合）の CPU 小型模擬検証 (`--mode cpu`) と実機 A/B 計測 CLI (`--mode real-ab`)。

.venv-h2o。オフライン。models/ とアダプタ原本には書き込まない。

例:
  # オフライン CPU 小型模擬比較（実重み・GPU 不使用）
  .venv-h2o/bin/python scripts/check_lora_fusion.py --mode cpu

  # 後日用: 実機で未融合 ImageRoute vs 8bit 融合 FusedImageRoute を比較（1 台ずつ順次実行）
  .venv-h2o/bin/python scripts/check_lora_fusion.py --mode real-ab \\
      --adapter runs/h2o-student/v3-s4/snapshot-500 \\
      --out results/h2o-lora-fusion-ab.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from jevdistill import comparison, h2o_eval, ui32  # noqa: E402
from jevdistill.lora_fusion import (  # noqa: E402
    FusedImageRoute,
    LoraFusionConfig,
    build_image_route,
)
from jevdistill.memory import FootprintMeter  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mode", choices=("cpu", "real-ab", "worker"), default="cpu")
    ap.add_argument("--model", default=str(ROOT / "models" / "h2o-lightning-4b-8bit"))
    ap.add_argument("--adapter", default="")
    ap.add_argument("--sets", default="screens,ja,ui32")
    ap.add_argument("--screens", default=str(ROOT / "data" / "screens-v3" / "eval.jsonl"))
    ap.add_argument("--ui32", default=str(ROOT / "data" / "ui32" / "eval.jsonl"))
    ap.add_argument("--dev-ja", default=str(ROOT / "data" / "dev-ja" / "dev_ja.jsonl"))
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "v2"))
    ap.add_argument("--limit", type=int, default=0, help="各セットの上限件数（0 で全件）")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--memory-mode", choices=("resident", "disk"), default="resident")
    ap.add_argument("--cache-limit-gb", type=float, default=1.0)
    ap.add_argument("--repeat-cache-mib", type=int, default=0)
    ap.add_argument("--no-blind", action="store_true", help="screens の無地画像対照を省く")
    ap.add_argument("--include-base", action="store_true", help="素の 8bit モデルも並べて文字一致を検証")
    ap.add_argument("--in-process", action="store_true", help="全腕を同一プロセスで順次実行（既定は腕ごとに別プロセス）")
    ap.add_argument("--allow-concurrent", action="store_true", help="学習プロセス稼働中でも実行を許可")
    ap.add_argument("--max-nll-diff", type=float, default=0.01, help="8bit 再量子化で許容する NLL 悪化上限")
    ap.add_argument("--max-ece-diff", type=float, default=0.01, help="8bit 再量子化で許容する ECE 悪化上限")
    ap.add_argument("--max-latency-ratio", type=float, default=1.05, help="未融合比の p95 遅延上限")
    ap.add_argument("--max-memory-add-gb", type=float, default=0.0, help=">0 のとき追加ピークメモリ上限 (GB)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-items", type=int, default=16, help="CPU 模擬テストの問題数（画像・文字各件数）")
    ap.add_argument("--arm", choices=("base", "unfused", "fused"), default="fused", help="worker モード専用の腕指定")
    ap.add_argument("--out", default="", help="結果 JSON の出力先")
    return ap


def _running_training_pids() -> list[int]:
    try:
        r = subprocess.run(
            ["pgrep", "-f", "train_h2o_student.py"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []
    if r.returncode != 0:
        return []
    mine = {os.getpid(), os.getppid()}
    return [int(line.strip()) for line in r.stdout.splitlines() if line.strip().isdigit() and int(line.strip()) not in mine]


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _argmax_unique(p: list[float]) -> int | None:
    top = max(p)
    hits = [i for i, x in enumerate(p) if x == top]
    return hits[0] if len(hits) == 1 else None


def _prob_diff_stats(rows_a: list[dict], rows_b: list[dict]) -> dict:
    diffs: list[float] = []
    flips: list[str] = []
    for ra, rb in zip(rows_a, rows_b, strict=True):
        pa, pb = ra.get("p"), rb.get("p")
        if pa is None or pb is None:
            continue
        dp = max(abs(float(x) - float(y)) for x, y in zip(pa, pb, strict=True))
        diffs.append(dp)
        if _argmax_unique(pa) != _argmax_unique(pb):
            flips.append(str(ra["id"]))
    return {
        "n": len(diffs),
        "max_abs_dp": max(diffs) if diffs else 0.0,
        "p95_abs_dp": _pct(diffs, 0.95),
        "mean_abs_dp": (sum(diffs) / len(diffs)) if diffs else 0.0,
        "argmax_flips": len(flips),
        "flip_ids": flips[:20],
    }


def compare_arms(
    unfused_arm: dict,
    fused_arm: dict,
    base_arm: dict | None = None,
    *,
    max_nll_diff: float = 0.01,
    max_ece_diff: float = 0.01,
    max_latency_ratio: float | None = 1.05,
    max_memory_add_gb: float = 0.0,
) -> dict:
    """未融合（基準）と 8bit 融合（候補）の速度・メモリ・確率差・退行を比較し判定を返す。"""
    worse: list[str] = []
    missing: list[str] = []
    row_regressions: list[list[str]] = []
    pair_regressions: list[str] = []
    prob_diff_by_set: dict[str, dict] = {}
    text_identical_vs_unfused: bool | None = None
    text_max_abs_dp = 0.0
    ui_changes: dict | None = None

    sets_u = unfused_arm.get("sets", {})
    sets_f = fused_arm.get("sets", {})
    if set(sets_u) != set(sets_f):
        missing.append(f"sets mismatch: {sorted(sets_u)} vs {sorted(sets_f)}")

    for sname in sorted(set(sets_u) & set(sets_f)):
        su, sf = sets_u[sname], sets_f[sname]
        ru, rf = su.get("rows", []), sf.get("rows", [])
        if len(ru) != len(rf) or len(ru) == 0:
            missing.append(f"{sname}: row count mismatch ({len(ru)} vs {len(rf)})")
            continue
        for x, y in zip(ru, rf, strict=True):
            if x.get("id") != y.get("id") or x.get("prompt") != y.get("prompt"):
                missing.append(f"{sname}: input mismatch at {x.get('id')}")
                break
            if x.get("skipped") or y.get("skipped") or x.get("p") is None or y.get("p") is None:
                missing.append(f"{sname}: skipped or unanswered at {x.get('id')}")
                break
        pstats = _prob_diff_stats(ru, rf)
        prob_diff_by_set[sname] = pstats

        is_text_only = all(not r.get("has_image", False) for r in ru)
        if is_text_only:
            text_max_abs_dp = max(text_max_abs_dp, float(pstats["max_abs_dp"]))
            is_id = pstats["max_abs_dp"] == 0.0
            text_identical_vs_unfused = is_id if text_identical_vs_unfused is None else (text_identical_vs_unfused and is_id)
            if not is_id:
                worse.append(f"{sname}: text output changed (max_abs_dp={pstats['max_abs_dp']:.3e})")

        for x, y in zip(ru, rf, strict=True):
            gold = x.get("gold")
            if gold is None:
                continue
            if h2o_eval.correct(x["p"], gold) and not h2o_eval.correct(y["p"], gold):
                row_regressions.append([sname, str(x["id"])])

        if sname == "screens":
            pairs = defaultdict(list)
            for x, y in zip(ru, rf, strict=True):
                if x.get("pair_id") is not None and x.get("gold") is not None:
                    pairs[x["pair_id"]].append((h2o_eval.correct(x["p"], x["gold"]), h2o_eval.correct(y["p"], y["gold"])))
            for pid, vals in pairs.items():
                if len(vals) == 2 and all(a for a, _ in vals) and not all(b for _, b in vals):
                    pair_regressions.append(str(pid))
            for block in ("image", "image_heldout_templates", "image_heldout_font"):
                bu, bf = su["summary"].get(block), sf["summary"].get(block)
                if block != "image" and all(not b or b.get("n") == 0 for b in (bu, bf)):
                    continue
                if not bu or not bf or "acc" not in bu or "acc" not in bf or bu.get("n") != bf.get("n"):
                    missing.append(f"screens.{block}")
                    continue
                if bf["acc"] < bu["acc"]:
                    worse.append(f"screens.{block}.acc")
                if bf.get("pair_acc") is not None and bu.get("pair_acc") is not None and bf["pair_acc"] < bu["pair_acc"]:
                    worse.append(f"screens.{block}.pair_acc")
                if bf["ece"] - bu["ece"] > max_ece_diff:
                    worse.append(f"screens.{block}.ece")
                if bf["nll"] - bu["nll"] > max_nll_diff:
                    worse.append(f"screens.{block}.nll")
        elif sname == ui32.SET:
            ui_u = [{"id": r["id"], "gold": r["gold"], "p": r["p"], "ui32": r["ui32"]} for r in ru]
            ui_f = [{"id": r["id"], "gold": r["gold"], "p": r["p"], "ui32": r["ui32"]} for r in rf]
            ui_changes = ui32.compare(ui_u, ui_f)
            for k, ids in ui_changes.items():
                if ids:
                    worse.append(f"ui32.{k}:{len(ids)}")
        else:
            su_m, sf_m = su["summary"], sf["summary"]
            if "acc" in su_m and "acc" in sf_m and sf_m["acc"] < su_m["acc"]:
                worse.append(f"{sname}.acc")
            if "ece" in su_m and "ece" in sf_m and sf_m["ece"] - su_m["ece"] > max_ece_diff:
                worse.append(f"{sname}.ece")
            if "nll" in su_m and "nll" in sf_m and sf_m["nll"] - su_m["nll"] > max_nll_diff:
                worse.append(f"{sname}.nll")

    latency_ratio: dict[str, dict] = {}
    lat_u = unfused_arm.get("latency_all", {})
    lat_f = fused_arm.get("latency_all", {})
    for bucket_name in sorted(set(lat_u) & set(lat_f)):
        lu, lf = lat_u[bucket_name], lat_f[bucket_name]
        p50_ratio = (lf["p50"] / lu["p50"]) if lu.get("p50") else None
        p95_ratio = (lf["p95"] / lu["p95"]) if lu.get("p95") else None
        latency_ratio[bucket_name] = {
            "unfused_p50_ms": lu.get("p50"),
            "fused_p50_ms": lf.get("p50"),
            "p50_ratio": p50_ratio,
            "unfused_p95_ms": lu.get("p95"),
            "fused_p95_ms": lf.get("p95"),
            "p95_ratio": p95_ratio,
        }
        if max_latency_ratio is not None and p95_ratio is not None and p95_ratio > max_latency_ratio:
            worse.append(f"latency.{bucket_name}.p95_ratio={p95_ratio:.3f}")

    mem_u = unfused_arm.get("memory", {})
    mem_f = fused_arm.get("memory", {})
    peak_u = mem_u.get("phys_footprint_peak_gb")
    peak_f = mem_f.get("phys_footprint_peak_gb")
    peak_diff = (peak_f - peak_u) if (peak_u is not None and peak_f is not None) else None
    mx_u = mem_u.get("mx_peak_memory_gb")
    mx_f = mem_f.get("mx_peak_memory_gb")
    mx_diff = (mx_f - mx_u) if (mx_u is not None and mx_f is not None) else None
    if max_memory_add_gb > 0 and peak_diff is not None and peak_diff > max_memory_add_gb:
        worse.append(f"memory.phys_footprint_peak_diff_gb={peak_diff:.3f}")

    text_identical_vs_base: bool | None = None
    if base_arm is not None:
        sb = base_arm.get("sets", {})
        for sname in sorted(set(sb) & set(sets_f)):
            rb = sb[sname].get("rows", [])
            rf = sets_f[sname].get("rows", [])
            if rb and all(not r.get("has_image", False) for r in rb):
                bstats = _prob_diff_stats(rb, rf)
                is_id = bstats["max_abs_dp"] == 0.0
                text_identical_vs_base = is_id if text_identical_vs_base is None else (text_identical_vs_base and is_id)
                if not is_id:
                    worse.append(f"{sname}: text differs from base (max_abs_dp={bstats['max_abs_dp']:.3e})")

    if row_regressions:
        worse.append(f"row_regressions:{len(row_regressions)}")
    if pair_regressions:
        worse.append(f"pair_regressions:{len(pair_regressions)}")

    status = "incomplete" if missing else "reject" if worse else "pass"
    return {
        "status": status,
        "adopt": status == "pass",
        "missing": missing,
        "worse": worse,
        "row_regressions": row_regressions,
        "pair_regressions": pair_regressions,
        "ui_changes": ui_changes,
        "prob_diff_by_set": prob_diff_by_set,
        "text_identical_vs_unfused": text_identical_vs_unfused,
        "text_max_abs_dp": text_max_abs_dp,
        "text_identical_vs_base": text_identical_vs_base,
        "latency_ratio": latency_ratio,
        "memory_diff_gb": {
            "phys_footprint_peak_diff_gb": peak_diff,
            "mx_peak_memory_diff_gb": mx_diff,
        },
    }


def _pack_eval_rows(recs: list[dict]) -> list[dict]:
    packed = []
    for r in recs:
        row = r["row"]
        tags = set(row.get("eval_tags") or [])
        if row.get("heldout_template"):
            tags.add("heldout_template")
        if row.get("font", "train_fonts") != "train_fonts":
            tags.add("heldout_font")
        packed.append(
            {
                "id": row["id"],
                "pair_id": row.get("pair_id"),
                "has_image": bool(row.get("images")),
                "tags": sorted(tags),
                "gold": row.get("gold"),
                "p": r.get("p"),
                "p_blind": r.get("p_blind"),
                "skipped": r.get("skipped"),
                "ms": r.get("ms"),
                "bucket": r.get("bucket"),
                "n_tokens": r.get("n_tokens"),
                "prompt": r.get("prompt"),
                "ui32": row.get("ui32"),
            }
        )
    return packed


def _read_jsonl(path: str, limit: int = 0, seed: int = comparison.SAMPLE_SEED) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if limit > 0 and len(rows) > limit:
        rows = random.Random(seed).sample(rows, limit)
    return rows


def _ja_rows() -> list[dict]:
    sys.path.insert(0, str(ROOT / "scripts"))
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


def _run_real_arm(args: argparse.Namespace, arm: str) -> dict:
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import mlx.core as mx
    from jevdistill.h2o_student import H2OStudent

    cache_bytes = int(args.cache_limit_gb * (1 << 30)) if args.cache_limit_gb > 0 else None
    if cache_bytes is not None:
        mx.set_cache_limit(cache_bytes)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    meter = FootprintMeter().start()
    st = H2OStudent(args.model)
    st.configure_cache(256, int(args.repeat_cache_mib) << 20)

    route = None
    predictor = st
    fusion_meta = None
    if arm == "unfused":
        route = build_image_route(st, args.adapter, fuse=False)
        predictor = route
        fusion_meta = route.metadata
    elif arm == "fused":
        cfg = LoraFusionConfig(
            enabled=True,
            dequantize=False,
            memory_mode=args.memory_mode,
            release_lora_weights=True,
            cache_limit_bytes=cache_bytes,
        )
        route = FusedImageRoute(st, args.adapter, config=cfg)
        predictor = route
        fusion_meta = route.metadata

    try:
        set_results: dict[str, dict] = {}
        all_recs: list[dict] = []
        blank_dir = None if args.no_blind else str(ROOT / "runs" / "h2o-eval-cache")
        for s in sets:
            if s == "ja":
                rows = _ja_rows()
            elif s == "screens":
                rows = _read_jsonl(args.screens, args.limit, args.seed)
            elif s == ui32.SET:
                rows = ui32.load(args.ui32)
            elif s == "dev_ja":
                rows = _read_jsonl(args.dev_ja, args.limit, args.seed)
            else:
                rows = _read_jsonl(os.path.join(args.data_dir, f"{s}.jsonl"), args.limit, args.seed)

            if rows:
                h2o_eval.run(predictor, rows[:1], max_tokens=args.max_tokens)
                st.configure_cache(256, int(args.repeat_cache_mib) << 20)
            blind = None if (args.no_blind or s in (ui32.SET, "ja", "dev_ja")) else blank_dir
            recs = h2o_eval.run(
                predictor,
                rows,
                max_tokens=args.max_tokens,
                blank_dir=blind,
                log_every=50,
                repeat_cache=bool(args.repeat_cache_mib),
            )
            if s == "screens":
                summary = h2o_eval.summarize_images(recs)
            elif s == ui32.SET:
                summary = ui32.summarize(ui32.items_from_recs(recs))
            else:
                summary = h2o_eval.summarize(recs)
            set_results[s] = {"summary": summary, "rows": _pack_eval_rows(recs)}
            all_recs.extend(recs)
        mem = meter.stop()
        if hasattr(mx, "get_peak_memory"):
            mem["mx_peak_memory_gb"] = mx.get_peak_memory() / 1e9
        if hasattr(mx, "get_active_memory"):
            mem["mx_active_memory_gb"] = mx.get_active_memory() / 1e9
        route_status = route.status() if route is not None else None
    finally:
        if route is not None:
            route.close()

    return {
        "arm": arm,
        "load_seconds": st.load_seconds,
        "fusion_meta": fusion_meta,
        "route_status": route_status,
        "sets": set_results,
        "latency_all": h2o_eval.summarize(all_recs)["latency_ms"],
        "memory": mem,
    }


def _run_worker_subprocess(args: argparse.Namespace, arm: str, tmp_dir: str) -> dict:
    out_file = os.path.join(tmp_dir, f"arm_{arm}.json")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode",
        "worker",
        "--arm",
        arm,
        "--model",
        args.model,
        "--adapter",
        args.adapter,
        "--sets",
        args.sets,
        "--screens",
        args.screens,
        "--ui32",
        args.ui32,
        "--dev-ja",
        args.dev_ja,
        "--data-dir",
        args.data_dir,
        "--limit",
        str(args.limit),
        "--max-tokens",
        str(args.max_tokens),
        "--memory-mode",
        args.memory_mode,
        "--cache-limit-gb",
        str(args.cache_limit_gb),
        "--repeat-cache-mib",
        str(args.repeat_cache_mib),
        "--seed",
        str(args.seed),
        "--out",
        out_file,
    ]
    if args.no_blind:
        cmd.append("--no-blind")
    subprocess.run(cmd, check=True)
    return json.loads(Path(out_file).read_text(encoding="utf-8"))


def run_cpu_mock(args: argparse.Namespace) -> dict:
    """CPU 上の小型 8bit 模擬モデルで、原本非破壊・再量子化差・文字完全復元・例外復元を検証する。"""
    import mlx.core as mx
    import mlx.nn as nn

    mx.set_default_device(mx.cpu)
    mx.random.seed(args.seed)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    with tempfile.TemporaryDirectory(prefix="jev_cpu_fusion_") as tmp:
        base_dir = Path(tmp) / "base-model"
        base_dir.mkdir()
        (base_dir / ".h2o_revision").write_text("cpu-mock-rev\n", encoding="utf-8")
        (base_dir / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 2}}))

        blocks = [
            SimpleNamespace(
                mlp=SimpleNamespace(
                    down_proj=nn.QuantizedLinear(64, 64, bias=False, group_size=64, bits=8, mode="affine")
                )
            )
            for _ in range(2)
        ]
        head = nn.Linear(64, 2, bias=False)
        mx.eval(
            [p for b in blocks for p in (b.mlp.down_proj.weight, b.mlp.down_proj.scales, b.mlp.down_proj.biases)]
            + [head.weight]
        )

        class MockStudent:
            def __init__(self):
                self.model_dir = str(base_dir)
                self.model = SimpleNamespace(training=False)
                self.lm = SimpleNamespace(model=SimpleNamespace(layers=blocks))
                self.lora_config = None
                self._labels = {}

            def prepare(self, row):
                return dict(row)

            def predict(self, prep, use_vision_cache=False):
                h = prep["x"]
                for b in self.lm.model.layers:
                    h = b.mlp.down_proj(h)
                logits = head(h)[0]
                probs = mx.softmax(logits.astype(mx.float32))
                mx.eval(probs)
                return [float(v) for v in probs.tolist()]

        student = MockStudent()
        adapter_dir = Path(tmp) / "adapter"
        adapter_dir.mkdir()
        weights = {}
        for i in range(2):
            p = f"language_model.model.layers.{i}.mlp.down_proj."
            weights[p + "lora_a"] = mx.random.normal((64, 4), dtype=mx.bfloat16) * 0.25
            weights[p + "lora_b"] = mx.random.normal((4, 64), dtype=mx.bfloat16) * 0.25
        mx.save_safetensors(str(adapter_dir / "adapters.safetensors"), weights)
        rel_base = os.path.normpath(os.path.relpath(str(base_dir), ROOT))
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "base_model_dir": rel_base,
                    "base_revision": "cpu-mock-rev",
                    "lora": {
                        "rank": 4,
                        "scale": 2.0,
                        "dropout": 0.0,
                        "keys": ["mlp.down_proj"],
                        "layers": [0, 1],
                        "n_modules": 2,
                    },
                }
            )
        )

        # 未融合 LoRA で接戦過ぎない入力を安定選別し、再量子化による偶発的な境界反転を避ける
        n = max(4, args.n_items)
        img_rows = []
        txt_rows = []
        with build_image_route(student, str(adapter_dir), fuse=False) as probe_route:
            idx = 0
            while len(img_rows) < n:
                xi = mx.random.normal((1, 64), dtype=mx.bfloat16)
                xt = mx.random.normal((1, 64), dtype=mx.bfloat16)
                mx.eval(xi, xt)
                cand_img = {"id": f"img-{idx}", "x": xi, "pixel_values": mx.ones((1,)), "has_image": True}
                p_img = probe_route.predict(cand_img)
                idx += 1
                if abs(p_img[0] - p_img[1]) < 0.05:
                    continue
                gold_img = [1.0, 0.0] if p_img[0] >= p_img[1] else [0.0, 1.0]
                cand_img["gold"] = gold_img
                img_rows.append(cand_img)

                cand_txt = {"id": f"txt-{len(txt_rows)}", "x": xt, "pixel_values": None, "has_image": False}
                p_txt = probe_route.predict(cand_txt)
                cand_txt["gold"] = [1.0, 0.0] if p_txt[0] >= p_txt[1] else [0.0, 1.0]
                txt_rows.append(cand_txt)

        def eval_route(arm_name: str, route) -> dict:
            meter = FootprintMeter().start()
            if hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()
            recs = {"mock_images": [], "mock_text": []}
            lat = {"image": [], "text_short": []}
            for r_img, r_txt in zip(img_rows, txt_rows):
                for kind, row, bname in (("mock_images", r_img, "image"), ("mock_text", r_txt, "text_short")):
                    t0 = time.perf_counter()
                    prep = route.prepare(row) if hasattr(route, "prepare") else student.prepare(row)
                    p = route.predict(prep)
                    dt = (time.perf_counter() - t0) * 1000
                    lat[bname].append(dt)
                    recs[kind].append(
                        {
                            "row": {
                                "id": row["id"],
                                "gold": row["gold"],
                                "images": ["mock.png"] if row["has_image"] else [],
                            },
                            "id": row["id"],
                            "has_image": row["has_image"],
                            "prompt": row["id"],
                            "gold": row["gold"],
                            "p": p,
                            "ms": dt,
                            "n_tokens": 16,
                            "bucket": bname,
                        }
                    )
            mem = meter.stop()
            if hasattr(mx, "get_peak_memory"):
                mem["mx_peak_memory_gb"] = mx.get_peak_memory() / 1e9
            sets_out = {}
            for k, rs in recs.items():
                sets_out[k] = {
                    "summary": h2o_eval.summarize(rs),
                    "rows": [
                        {
                            "id": r["id"],
                            "has_image": r["has_image"],
                            "prompt": r["prompt"],
                            "gold": r["gold"],
                            "p": r["p"],
                            "ms": r["ms"],
                        }
                        for r in rs
                    ],
                }
            return {
                "arm": arm_name,
                "sets": sets_out,
                "latency_all": {
                    b: {"n": len(v), "p50": _pct(v, 0.5), "p95": _pct(v, 0.95)}
                    for b, v in lat.items()
                },
                "memory": mem,
            }

        base_arm = eval_route("base", student)
        with build_image_route(student, str(adapter_dir), fuse=False) as r_unfused:
            unfused_arm = eval_route("unfused", r_unfused)
            assert r_unfused.is_base()

        with FusedImageRoute(student, str(adapter_dir), enabled=True, memory_mode=args.memory_mode) as r_fused:
            fused_arm = eval_route("fused", r_fused)
            fusion_meta = dict(r_fused.metadata)
            fusion_stats = dict(r_fused.stats)
            assert r_fused.is_base()

        comp = compare_arms(
            unfused_arm,
            fused_arm,
            base_arm=base_arm,
            max_nll_diff=args.max_nll_diff,
            max_ece_diff=args.max_ece_diff,
            max_latency_ratio=None,  # CPU 極小モックのサブミリ秒 Python 揺らぎでは遅延ゲート判定しない
            max_memory_add_gb=args.max_memory_add_gb,
        )
        return {
            "mode": "cpu-mock",
            "hardware": "CPU only (synthetic 8bit QuantizedLinear mock; no real weights or GPU)",
            "memory_mode": args.memory_mode,
            "fusion_meta": fusion_meta,
            "fusion_stats": fusion_stats,
            "arms": {"base": base_arm, "unfused": unfused_arm, "fused": fused_arm},
            "comparison": comp,
        }


def run_real_ab(args: argparse.Namespace) -> dict:
    if not args.adapter:
        raise SystemExit("--mode real-ab には --adapter が必要です")
    if not args.allow_concurrent:
        pids = _running_training_pids()
        if pids:
            raise SystemExit(
                f"train_h2o_student.py が稼働中 (PID={pids}) のため実機計測を中止しました（--allow-concurrent で強制可）"
            )
    arms_order = (["base"] if args.include_base else []) + ["unfused", "fused"]
    arms: dict[str, dict] = {}
    if args.in_process:
        for arm in arms_order:
            arms[arm] = _run_real_arm(args, arm)
    else:
        with tempfile.TemporaryDirectory(prefix="jev_fusion_ab_") as tmp:
            for arm in arms_order:
                arms[arm] = _run_worker_subprocess(args, arm, tmp)
    comp = compare_arms(
        arms["unfused"],
        arms["fused"],
        base_arm=arms.get("base"),
        max_nll_diff=args.max_nll_diff,
        max_ece_diff=args.max_ece_diff,
        max_latency_ratio=args.max_latency_ratio,
        max_memory_add_gb=args.max_memory_add_gb,
    )
    return {
        "mode": "real-ab",
        "model": os.path.relpath(args.model, ROOT) if os.path.exists(args.model) else args.model,
        "adapter": args.adapter,
        "settings": {
            "sets": [s.strip() for s in args.sets.split(",") if s.strip()],
            "limit": args.limit,
            "max_tokens": args.max_tokens,
            "memory_mode": args.memory_mode,
            "cache_limit_gb": args.cache_limit_gb,
            "repeat_cache_mib": args.repeat_cache_mib,
            "blind": not args.no_blind,
            "in_process": args.in_process,
        },
        "arms": arms,
        "comparison": comp,
    }


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.mode == "worker":
        if not args.out:
            ap.error("--mode worker には --out が必要です")
        res = _run_real_arm(args, args.arm)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        return 0

    res = run_cpu_mock(args) if args.mode == "cpu" else run_real_ab(args)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    summary = {
        "mode": res["mode"],
        "status": res["comparison"]["status"],
        "adopt": res["comparison"]["adopt"],
        "text_identical_vs_unfused": res["comparison"]["text_identical_vs_unfused"],
        "text_identical_vs_base": res["comparison"]["text_identical_vs_base"],
        "prob_diff_by_set": res["comparison"]["prob_diff_by_set"],
        "latency_ratio": res["comparison"]["latency_ratio"],
        "memory_diff_gb": res["comparison"]["memory_diff_gb"],
        "worse": res["comparison"]["worse"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if res["comparison"]["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
