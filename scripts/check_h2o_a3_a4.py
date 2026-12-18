"""A-3（短文のみ勾配再計算を省略）と A-4（dev の凍結画像特徴をディスクから再利用）の実機 A/B 検証。
.venv-h2o。オフライン（手元の重みと教材だけ）。models/ と vendor/ には書かない。

注意: 本番学習（train_h2o_student.py）の稼働中は GPU 競合を防ぐため起動を拒否する。
完了後に実行する例:
  .venv-h2o/bin/python scripts/check_h2o_a3_a4.py --mode all --out results/h2o-a3-a4-ab.json
"""
from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("all", "a3", "a4"), default="all")
    ap.add_argument("--thresholds", default="153,200,260", help="A-3 で比較する --grad-checkpoint-skip-text-tokens の候補")
    ap.add_argument("--text-targets", default="120,153,200,260,450", help="A-3 で測る文字問のトークン長")
    ap.add_argument("--image-targets", default="500,900", help="A-3 で測る画像問のトークン長（常に再計算されること）")
    ap.add_argument("--dev-images", type=int, default=16, help="A-4 で使う screens-v3/dev.jsonl の件数")
    ap.add_argument("--dev-texts", type=int, default=16, help="A-4 で使う dev_ja.jsonl の件数")
    ap.add_argument("--cache-labels", action="store_true", help="A-4 の B 側で --cache-labels も併用する")
    ap.add_argument("--abort-gb", type=float, default=19.0, help="MLX peak がこれを超えたら残りの重い条件を中止")
    ap.add_argument("--cache-limit-gb", type=float, default=2.0, help="MLX キャッシュ上限（GB）")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "h2o-a3-a4-ab.json"))
    ap.add_argument("--allow-concurrent", action="store_true", help="train_h2o_student.py 稼働中でも実行を許可")
    return ap


def _running_training_pids() -> list[int]:
    try:
        r = subprocess.run(["pgrep", "-f", "train_h2o_student.py"], capture_output=True, text=True, check=False)
    except OSError:
        return []
    if r.returncode != 0:
        return []
    mine = {os.getpid(), os.getppid()}
    pids = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.isdigit() and int(line) not in mine:
            pids.append(int(line))
    return pids


def _read_jsonl(path: str, limit: int | None = None) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


def _pick_by_tokens(st, rows: list[dict], targets: list[int], step: int) -> list[dict]:
    out, seen = [], set()
    for t in targets:
        best = None
        for r in rows[::step]:
            if r["id"] in seen:
                continue
            n = st.prepare(r)["n_tokens"]
            if best is None or abs(n - t) < abs(best[0] - t):
                best = (n, r)
            if abs(n - t) <= max(6, t // 50):
                break
        if best is not None:
            seen.add(best[1]["id"])
            out.append(best[1])
    return out


def run_a3(st, args) -> dict:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from jevdistill.h2o_student import distill_loss
    from jevdistill.memory import FootprintMeter

    lic = json.load(open(os.path.join(ROOT, "licenses.json"), encoding="utf-8"))["sources"]
    text_rows = _read_jsonl(os.path.join(ROOT, "data", "v2", "train.jsonl"))
    text_rows = [r for r in text_rows if r.get("target") is not None and (lic.get(r.get("source")) or {}).get("tier") == "ok"]
    img_rows = _read_jsonl(os.path.join(ROOT, "data", "screens-v3", "train.jsonl"))

    text_targets = [int(x) for x in args.text_targets.split(",") if x.strip()]
    image_targets = [int(x) for x in args.image_targets.split(",") if x.strip()]
    thresholds = [int(x) for x in args.thresholds.split(",") if x.strip()]

    cases = [("text", r) for r in _pick_by_tokens(st, text_rows, text_targets, 5)]
    cases += [("image", dict(r, ref=[0.5] * len(r["gold"]))) for r in _pick_by_tokens(st, img_rows, image_targets, 1)]
    cases.sort(key=lambda kc: st.prepare(kc[1])["n_tokens"])

    st.model.train()
    holder = {}

    def loss_fn():
        p = holder["prep"]
        z = st.label_logits(p, use_vision_cache=True)
        return distill_loss(z, p, **holder["w"])[0]

    vg = nn.value_and_grad(st.model, loss_fn)
    weights = {
        "text": {"w_teacher": 1.0, "w_gold": 0.1, "w_ref": 0.0},
        "image": {"w_teacher": 0.0, "w_gold": 1.0, "w_ref": 0.5},
    }

    def measure(prep, kind, skip_tokens):
        st.grad_checkpoint = True
        st.grad_checkpoint_skip_text_tokens = skip_tokens
        used_ckpt = st.should_grad_checkpoint(prep)
        holder["prep"], holder["w"] = prep, weights[kind]
        if prep["pixel_values"] is not None:
            st._image_features(prep)
        mx.eval(st.model.trainable_parameters())
        mx.clear_cache()
        mx.reset_peak_memory()
        meter = FootprintMeter().start()
        t0 = time.perf_counter()
        loss, g = vg()
        mx.eval(loss, g)
        dt = time.perf_counter() - t0
        mem = meter.stop()
        return float(loss.item()), dict(tree_flatten(g)), {
            "used_checkpoint": used_ckpt,
            "s": round(dt, 3),
            "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 2),
            "footprint_gb": mem.get("phys_footprint_peak_gb"),
        }

    out_cases = []
    aborted = None
    for kind, row in cases:
        prep = st.prepare(row)
        rec = {"kind": kind, "id": row["id"], "n_tokens": prep["n_tokens"]}
        if aborted:
            rec["skipped"] = aborted
            out_cases.append(rec)
            continue
        l0, g0, m0 = measure(prep, kind, 0)
        rec["baseline"] = {"loss": l0, **m0}
        rec["thresholds"] = {}
        peak_seen = m0["mlx_peak_gb"]
        for th in thresholds:
            l1, g1, m1 = measure(prep, kind, th)
            num = den = mad = 0.0
            for k in g0:
                d = g1[k].astype(mx.float32) - g0[k].astype(mx.float32)
                num += float(mx.sum(d * d).item())
                den += float(mx.sum(g0[k].astype(mx.float32) ** 2).item())
                mad = max(mad, float(mx.max(mx.abs(d)).item()))
            rec["thresholds"][str(th)] = {
                "loss": l1,
                **m1,
                "speedup": round(m0["s"] / max(m1["s"], 1e-9), 3),
                "loss_abs_diff": abs(l1 - l0),
                "grad_rel_l2_diff": (num ** 0.5) / max(den ** 0.5, 1e-30),
                "grad_max_abs_diff": mad,
            }
            peak_seen = max(peak_seen, m1["mlx_peak_gb"])
            del g1
        del g0
        out_cases.append(rec)
        print("A-3:", json.dumps(rec, ensure_ascii=False), flush=True)
        if peak_seen > args.abort_gb:
            aborted = f"直前の peak が {args.abort_gb}GB を超えたため中止"
    st.grad_checkpoint = False
    st.grad_checkpoint_skip_text_tokens = 0
    return {"thresholds": thresholds, "abort_gb": args.abort_gb, "cases": out_cases}


def _corrupt_temp_cache_file(temp_root: str, target_file: str) -> None:
    """自作した一時ディレクトリ配下の正規キャッシュファイルだけを安全に破損させる。"""
    from jevdistill.vision_disk_cache import (
        _ENTRY_NAME_RE,
        _NAMESPACE_DIR,
        _SHARD_RE,
        inspect_safetensors_meta,
        is_owned_safetensors_meta,
    )

    if not temp_root or not os.path.lexists(temp_root) or os.path.islink(temp_root) or not os.path.isdir(temp_root):
        raise ValueError(f"invalid temp_root: {temp_root!r}")
    ns_dir = os.path.join(temp_root, _NAMESPACE_DIR)
    if not os.path.lexists(ns_dir) or os.path.islink(ns_dir) or not os.path.isdir(ns_dir):
        raise ValueError(f"missing cache namespace in temp_root: {ns_dir!r}")
    if not target_file or not os.path.lexists(target_file) or os.path.islink(target_file):
        raise ValueError(f"target_file is missing or symlink: {target_file!r}")
    if not stat.S_ISREG(os.lstat(target_file).st_mode):
        raise ValueError(f"target_file is not a regular file: {target_file!r}")

    real_ns = os.path.realpath(ns_dir)
    real_target = os.path.realpath(target_file)
    try:
        common = os.path.commonpath([real_ns, real_target])
    except ValueError as exc:
        raise ValueError(f"target_file outside namespace: {target_file!r}") from exc
    if common != real_ns or real_target == real_ns:
        raise ValueError(f"target_file escapes namespace: {target_file!r}")

    parent_dir = os.path.dirname(real_target)
    shard_name = os.path.basename(parent_dir)
    if os.path.dirname(parent_dir) != real_ns or not _SHARD_RE.fullmatch(shard_name):
        raise ValueError(f"unexpected shard directory: {parent_dir!r}")
    m = _ENTRY_NAME_RE.fullmatch(os.path.basename(real_target))
    if not m or m.group(1)[:2] != shard_name:
        raise ValueError(f"unexpected cache entry filename: {target_file!r}")
    is_valid, meta = inspect_safetensors_meta(real_target)
    if not is_valid or not is_owned_safetensors_meta(meta, entry_key=m.group(1)):
        raise ValueError(f"refusing to corrupt unowned file: {target_file!r}")

    fd = os.open(real_target, os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0))
    try:
        os.write(fd, b"CORRUPT_SAFETENSORS_HEADER")
    finally:
        os.close(fd)


def run_a4(st, args) -> dict:
    import mlx.core as mx

    from jevdistill import h2o_eval
    from jevdistill.memory import FootprintMeter

    dev_imgs = _read_jsonl(os.path.join(ROOT, "data", "screens-v3", "dev.jsonl"), limit=args.dev_images)
    dev_txts = _read_jsonl(os.path.join(ROOT, "data", "dev-ja", "dev_ja.jsonl"), limit=args.dev_texts)
    st.model.eval()

    def eval_pass(repeat_cache: bool) -> tuple[list[dict], dict]:
        mx.clear_cache()
        mx.reset_peak_memory()
        meter = FootprintMeter().start()
        t0 = time.perf_counter()
        recs = h2o_eval.run(st, dev_txts) + h2o_eval.run(st, dev_imgs, repeat_cache=repeat_cache)
        dt = time.perf_counter() - t0
        mem = meter.stop()
        return recs, {
            "seconds": round(dt, 3),
            "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 2),
            "footprint_gb": mem.get("phys_footprint_peak_gb"),
        }

    # Baseline A: repeat_cache=False, disk cache OFF, cache_labels=False
    st.configure_cache(256, 256 << 20)
    st.configure_disk_cache(None, 0, 0)
    st.cache_labels = False
    base_p1, base_m1 = eval_pass(repeat_cache=False)
    base_p2, base_m2 = eval_pass(repeat_cache=False)

    with tempfile.TemporaryDirectory(prefix="jevdistill-a4-ab-") as disk_dir:
        st.configure_cache(256, 256 << 20)
        st.configure_disk_cache(disk_dir, max_bytes=1024 << 20, max_count=2048)
        st.set_disk_cache_enabled(True)
        st.cache_labels = args.cache_labels

        cand_p1, cand_m1 = eval_pass(repeat_cache=True)
        cand_m1["disk_cache"] = st._vision_disk_cache.stats()

        # 学習中の RAM キャッシュ追い出しを模擬して RAM だけ空にする
        st.configure_cache(256, 256 << 20)
        cand_p2, cand_m2 = eval_pass(repeat_cache=True)
        cand_m2["disk_cache"] = st._vision_disk_cache.stats()

        def max_prob_diff(recs_a, recs_b):
            return max(
                abs(pa - pb)
                for a, b in zip(recs_a, recs_b, strict=True)
                for pa, pb in zip(a["p"], b["p"], strict=True)
            )

        # 破損時フォールバック検査（自作 TemporaryDirectory 内の dev_imgs[0] の正規キャッシュファイルだけを破損させる）
        corrupt_check = {"tested": False}
        if dev_imgs:
            from jevdistill.vision_disk_cache import make_disk_entry_key, normalize_grid

            prep0 = st.prepare(dev_imgs[0])
            weights_fp, dtype_str = st.vision_fingerprint()
            disk_key0 = make_disk_entry_key(
                prep0["image_key"],
                st._processor_fp_cached(),
                (st.min_pixels, st.max_pixels),
                weights_fp,
                dtype_str,
                normalize_grid(prep0["grid"]),
            )
            target_file = st._vision_disk_cache.entry_path(disk_key0)
            if os.path.exists(target_file):
                _corrupt_temp_cache_file(disk_dir, target_file)
                st.configure_cache(256, 256 << 20)
                c_before = st._vision_disk_cache.corrupt
                h_before = st._vision_disk_cache.hits
                rec_img0 = h2o_eval.run(st, dev_imgs[:1], repeat_cache=True)
                c_after = st._vision_disk_cache.corrupt
                st.configure_cache(256, 256 << 20)
                rec_img0_healed = h2o_eval.run(st, dev_imgs[:1], repeat_cache=True)
                h_after = st._vision_disk_cache.hits
                base_img0 = [r for r in base_p1 if r["row"]["id"] == dev_imgs[0]["id"]]
                corrupt_check = {
                    "tested": True,
                    "corrupt_increment": c_after - c_before,
                    "healed_hit_increment": h_after - h_before,
                    "max_prob_abs_diff": max_prob_diff(base_img0, rec_img0),
                    "healed_prob_abs_diff": max_prob_diff(base_img0, rec_img0_healed),
                }

        st.configure_disk_cache(None, 0, 0)
        st.cache_labels = False

    out = {
        "dev_images": len(dev_imgs),
        "dev_texts": len(dev_txts),
        "cache_labels": args.cache_labels,
        "baseline": {"pass1": base_m1, "pass2": base_m2},
        "candidate": {
            "pass1_cold_write": cand_m1,
            "pass2_warm_disk": cand_m2,
            "max_prob_abs_diff_pass1": max_prob_diff(base_p1, cand_p1),
            "max_prob_abs_diff_pass2": max_prob_diff(base_p2, cand_p2),
            "speedup_pass1": round(base_m1["seconds"] / max(cand_m1["seconds"], 1e-9), 3),
            "speedup_pass2": round(base_m2["seconds"] / max(cand_m2["seconds"], 1e-9), 3),
        },
        "corruption_recovery": corrupt_check,
    }
    print("A-4:", json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    ap = build_parser()
    args = ap.parse_args()
    if not args.allow_concurrent:
        pids = _running_training_pids()
        if pids:
            sys.exit(f"train_h2o_student.py が稼働中（PID={pids}）のため GPU 競合を避けて中止。完了後に実行する")

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    from jevdistill.h2o_student import H2OStudent

    mx.set_cache_limit(int(args.cache_limit_gb * (1 << 30)))
    st = H2OStudent()
    res = {"mode": args.mode, "cache_limit_gb": args.cache_limit_gb}
    if args.mode in ("all", "a3"):
        st.add_lora(rank=16, scale=2.0)
        mx.random.seed(0)
        upd = [
            (k, mx.random.normal(v.shape, scale=0.02).astype(v.dtype))
            for k, v in tree_flatten(st.model.trainable_parameters())
            if "lora_b" in k or k.endswith(".B")
        ]
        st.model.update(tree_unflatten(upd))
        mx.eval(st.model.trainable_parameters())
        res["a3"] = run_a3(st, args)
    if args.mode in ("all", "a4"):
        res["a4"] = run_a4(st, args)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("保存:", args.out)


if __name__ == "__main__":
    main()
