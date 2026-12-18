"""独立最終評価ベンチ（ib-v1）を H2O（元の 8bit、または LoRA の生徒）で予測し、make_independent_bench.py の score / compare
が読む JSONL を書く。.venv-h2o で動かす。

注意: MLX でモデルを読む（GPU を使う）。学習中は動かさない（既定で train_h2o_student.py が動いていれば止まる）。
最終評価専用: 候補ごとに何度も回して選ぶ用途に使わない（INDEPENDENT_BENCH.md）。読み出しは本番と同じ
jevdistill.h2o_eval.run（shim の問い・one-way・serve_config の温度）。models/ と runs/ には書かない。

  .venv-h2o/bin/python scripts/predict_independent_bench.py --out results/independent-bench/pred-base.jsonl
  .venv-h2o/bin/python scripts/predict_independent_bench.py --adapter runs/h2o-student/<name>/best \\
      --out results/independent-bench/pred-<name>.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import independent_bench as ib  # noqa: E402


def training_running() -> bool:
    try:
        out = subprocess.run(["pgrep", "-f", "train_h2o_student.py"], capture_output=True, text=True, timeout=10)
        return bool(out.stdout.strip())
    except Exception:  # noqa: BLE001
        return False


def adapter_digest(path):
    if not path:
        return None
    files = []
    for dp, _, fns in os.walk(path):
        for fn in sorted(fns):
            fp = os.path.join(dp, fn)
            files.append((os.path.relpath(fp, path), ib.file_sha256(fp)))
    return ib.sha256_bytes(ib.canon(sorted(files)).encode())


def predict(student, rows, max_tokens=None, blank_dir=None, log_every=0):
    """h2o_eval.run（本番と同じ読み出し）で予測し、予測ファイルの行にする。p は行の並び（文字は options、画像は q の順）。"""
    from jevdistill.h2o_eval import run

    out = []
    for rec in run(student, rows, max_tokens=max_tokens, blank_dir=blank_dir, log_every=log_every):
        r = {"id": rec["row"]["id"], "n_tokens": rec.get("n_tokens"), "names": rec.get("names"),
             "labels": rec.get("labels"), "prompt": rec.get("prompt")}
        if "p" in rec:
            r.update({"p": rec["p"], "ms": rec.get("ms")})
            if rec.get("p_blind") is not None:
                r["p_blind"] = rec["p_blind"]
        else:
            r["skipped"] = rec.get("skipped")
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=ib.DEFAULT_OUT)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "h2o-lightning-4b-8bit"))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--blind-dir", default=None, help="画像を無地に替えた予測も取る（文字だけで当てていないかの確認）")
    ap.add_argument("--allow-during-training", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} は既にある（上書きしない）")
    if training_running() and not a.allow_during_training:
        sys.exit("train_h2o_student.py が動いている。学習と GPU・メモリを取り合うので止める（--allow-during-training で無視）")
    rows, man = ib.load_bench(a.data)
    errs = ib.verify_manifest(a.data, rows, man)
    if errs:
        sys.exit(f"ベンチが manifest と合わない: {errs[:5]}")
    from jevdistill.h2o_student import H2OStudent

    st = H2OStudent(a.model)
    if a.adapter:
        st.load_adapters(a.adapter)
    out = predict(st, rows, max_tokens=a.max_tokens, blank_dir=a.blind_dir, log_every=50)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ib.write_jsonl(a.out, out)
    meta = {"bench": ib.VERSION, "bench_digest": man["digest"], "model": os.path.relpath(a.model, ROOT),
            "adapter": a.adapter, "adapter_digest": adapter_digest(a.adapter), "rows": len(rows),
            "predicted": sum(1 for r in out if "p" in r), "blind": bool(a.blind_dir)}
    with open(a.out + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
