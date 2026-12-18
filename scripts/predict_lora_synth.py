"""lora-synth の行を H2O（元の 8bit、または LoRA の生徒）で予測し、make_lora_synth.py score と improvement_cycle が読む
JSONL と、その出どころの記録（`<out>.prov.json`）を書く。.venv-h2o で動かす。

注意: MLX でモデルを読む（GPU を使う）。学習中は動かさない（メモリと GPU を取り合う）。読み出しは本番と同じ
jevdistill.h2o_eval.run（shim の問い・one-way・serve_config の温度）。models/ と runs/ には書かない。

出どころの記録（jevdistill/pred_provenance.py）: 基盤モデルの全ファイルと adapter（adapters.safetensors・adapter_config.json）の
sha256、推論の条件（max_tokens・serve_config の指紋・ラベル・画素・推論コードの sha256・ライブラリの版）、入力（分割・元ファイルの
sha256・行ごとの内容の sha256・画像の照合）、予測ファイルの sha256。improvement_cycle はこれを照合し、更新時刻には頼らない。

モデルを読む前に確かめて止めること: 出力が既にある・求めた分割が無い・行が 0 件・id の重複・画像の中身の違い・
adapter がこの基盤のものでない（expert_router と同じ検査。load_weights(strict=False) は合わない重みを黙って捨てるため）。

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

from jevdistill import expert_router as er  # noqa: E402
from jevdistill import pred_provenance as prov  # noqa: E402
from jevdistill import synth_core as core  # noqa: E402


def load_rows(data, splits, extra=()):
    """予測する行と、元のファイルの sha256（出どころの記録に入れる）。"""
    by_split = core.load_dataset(data)
    rows, sources = [], {}
    for s in splits:
        p = os.path.abspath(os.path.join(data, f"{s}.jsonl"))
        if s not in by_split:
            raise prov.ProvenanceError("missing", f"求めた分割のファイルが無い: {p}")
        rows += by_split[s]
        sources[p] = prov.file_sha(p)
    for p in extra or ():
        rows += core.read_jsonl(p)
        sources[os.path.abspath(p)] = prov.file_sha(p)
    if not rows:
        raise prov.ProvenanceError("missing", "予測する行が無い")
    ids = [r.get("id") for r in rows]
    if None in ids or len(set(ids)) != len(ids):
        raise prov.ProvenanceError("mismatch", "予測する行の id が欠けているか重複している")
    return rows, sources


def check_adapter(adapter_dir, model_dir):
    """adapter がこの基盤の LoRA として読めるか（見出しと設定だけ。重みは読まない）。"""
    cfg, _sha = er.load_adapter_config(os.path.join(adapter_dir, er.CONFIG_FILE))
    er.check_adapter(os.path.join(adapter_dir, er.ADAPTER_FILE), cfg, er.base_identity(model_dir))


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
    try:
        rows, sources = load_rows(a.data, splits, a.extra)
        if a.adapter:
            check_adapter(a.adapter, a.model)
        prov.verify_images(rows)
        before = prov.fingerprint_inputs(a.model, a.adapter)  # モデルを読む前の指紋
    except (prov.ProvenanceError, er.RouterError) as e:
        sys.exit(f"予測しない: {e}")
    from jevdistill.h2o_student import H2OStudent

    st = H2OStudent(a.model)
    if a.adapter:
        st.load_adapters(a.adapter)
    man = prov.predict_to_file(st, rows, a.out, model_dir=a.model, adapter_dir=a.adapter, max_tokens=a.max_tokens,
                               splits=splits, sources=sources, before=before)  # 本物の H2OStudent なので simulated=false
    print(json.dumps({"rows": len(rows), "predicted": man["output"]["predicted"], "skipped": man["output"]["skipped"],
                      "out": a.out, "provenance": prov.prov_path(a.out), "model_sha256": man["model"]["sha256"],
                      "adapter_sha256": (man["adapter"] or {}).get("adapters_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
