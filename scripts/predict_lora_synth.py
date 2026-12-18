"""lora-synth の行を H2O（元の 8bit、または LoRA の生徒）で予測し、make_lora_synth.py score と improvement_cycle が読む
JSONL と、その出どころの記録（`<out>.prov.json`）を書く。.venv-h2o で動かす。

注意: MLX でモデルを読む（GPU を使う）。学習中は動かさない（メモリと GPU を取り合う）。読み出しは本番と同じ
jevdistill.h2o_eval.run（shim の問い・one-way・serve_config の温度）。models/ と runs/ には書かない。

出どころの記録（jevdistill/pred_provenance.py）: 基盤モデルの全ファイルと adapter（adapters.safetensors・adapter_config.json）の
sha256、推論の条件（max_tokens・serve_config の指紋・ラベル・画素・推論コードの sha256・ライブラリの版）、入力（分割・元ファイルの
sha256・行ごとの内容の sha256）、予測ファイルの sha256。improvement_cycle はこれを照合し、ファイルの更新時刻には頼らない。

  .venv-h2o/bin/python scripts/predict_lora_synth.py --data data/lora-synth/v1-small --splits train,eval \\
      --out results/lora-synth-pred-base.jsonl
  .venv-h2o/bin/python scripts/predict_lora_synth.py --adapter runs/h2o-student/<name>/best --out results/lora-synth-pred-<name>.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import pred_provenance as prov  # noqa: E402
from jevdistill import synth_core as core  # noqa: E402


def load_rows(data, splits, extra=()):
    """予測する行と、元のファイルの sha256（出どころの記録に入れる）。"""
    by_split = core.load_dataset(data)
    rows, sources = [], {}
    for s in splits:
        p = os.path.abspath(os.path.join(data, f"{s}.jsonl"))
        if s in by_split:
            rows += by_split[s]
            sources[p] = prov.file_sha(p)
    for p in extra or ():
        rows += core.read_jsonl(p)
        sources[os.path.abspath(p)] = prov.file_sha(p)
    return rows, sources


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "lora-synth", "v1-small"))
    ap.add_argument("--extra", action="append", help="類題の train.jsonl（複数可）")
    ap.add_argument("--splits", default="train,dev,eval")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "h2o-lightning-4b-8bit"))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for p in (a.out, prov.prov_path(a.out)):
        if os.path.exists(p):
            sys.exit(f"{p} は既にある（上書きしない）")
    splits = [s for s in a.splits.split(",") if s]
    rows, sources = load_rows(a.data, splits, a.extra)
    from jevdistill.h2o_student import H2OStudent

    st = H2OStudent(a.model)
    if a.adapter:
        st.load_adapters(a.adapter)
    man = prov.predict_to_file(st, rows, a.out, model_dir=a.model, adapter_dir=a.adapter, max_tokens=a.max_tokens,
                               splits=splits, sources=sources)  # 本物の H2OStudent なので simulated=false になる
    print(json.dumps({"rows": len(rows), "predicted": man["output"]["predicted"], "skipped": man["output"]["skipped"],
                      "out": a.out, "provenance": prov.prov_path(a.out), "model_sha256": man["model"]["sha256"],
                      "adapter_sha256": (man["adapter"] or {}).get("adapters_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
