"""予測ファイル（lora-synth の予測 JSONL）の出どころの記録と照合。mlx も torch も import しない。ネットワークに出ない。

scripts/predict_lora_synth.py が予測と一緒に `<予測>.prov.json`（出どころの記録）を書き、improvement_cycle が受け取るときに
照合する。ファイルの更新時刻（mtime）には頼らない。記録して照合するもの:

  model      … 基盤モデルのフォルダの全ファイルの sha256（重み・設定・トークナイザー・shim・serve_config）と、その要約の指紋
  adapter    … adapters.safetensors と adapter_config.json の sha256（元の 8bit なら null）
  inference  … 読み出し方（h2o_eval.run・repeat_cache・白紙対照なし）、max_tokens、serve_config の指紋（温度・ラベル・
               テンプレート）、ラベルのトークン、画素の範囲、推論のコードの sha256、ライブラリの版、Python の版
  input      … 分割、元のファイルの sha256、行数、行ごとの内容の sha256 を並べた指紋（予測の各行にも row_sha256 を書く）
  output     … 予測ファイルそのものの sha256・行数・予測できた数・飛ばした数
  simulated  … 本物の H2O で予測したのでなければ true（試験・模擬）
  manifest_sha256 … この記録自身の指紋（書き換えの検出）

予測の各行は {"id", "p", "n_tokens", "row_sha256", "names", "labels", "prompt"}（飛ばした行は p の代わりに "skipped"）。
synth_score.load_predictions は余分な欄を読まないので、既存の採点（make_lora_synth.py score）もそのまま読める。

限界: 鍵による署名ではない。取り違え・欠落・古い形式・うっかりの書き換え・模擬の混入は見つけるが、記録ごと作り直す
意図的な偽造は防げない（偽造には人がコードを書く必要がある）。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform

PROV_SCHEMA = "lora-synth-pred-prov-v1"
PROV_SUFFIX = ".prov.json"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 予測の結果を左右するコード（synth_score.py は使わない: 読み出しは h2o_eval.run を直接呼ぶ）
INFERENCE_CODE = ("scripts/predict_lora_synth.py", "jevdistill/pred_provenance.py", "jevdistill/h2o_eval.py",
                  "jevdistill/h2o_student.py", "jevdistill/h2o_prompt.py", "jevdistill/feature_cache.py",
                  "jevdistill/vision_disk_cache.py")
VERSIONED = ("mlx", "mlx-vlm", "mlx-lm", "transformers", "Pillow", "numpy")
SKIP_NAMES = {".DS_Store"}
SKIP_DIRS = {"__pycache__"}


class ProvenanceError(Exception):
    """予測を受け付けない理由。kind: missing / old_format / tampered / mismatch / simulated"""

    def __init__(self, kind, msg):
        super().__init__(msg)
        self.kind = kind


# ---------------------------------------------------------------- 指紋
def canon(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def row_sha(row) -> str:
    """行の内容の指紋（JSON の正規形）。予測する側と受け取る側で同じ関数を使う。"""
    return sha_bytes(canon(row))


def rows_digest(pairs) -> str:
    """[(id, row_sha256), ...]（並び順のまま）の指紋。"""
    return sha_bytes(canon([[str(i), s] for i, s in pairs]))


def model_fingerprint(model_dir) -> dict:
    """基盤モデルのフォルダの全ファイル（__pycache__ と .DS_Store を除く。隠しファイルの .h2o_revision も含む）の sha256。"""
    root = os.path.abspath(model_dir)
    if not os.path.isdir(root):
        raise ProvenanceError("missing", f"基盤モデルのフォルダが無い: {root}")
    files = {}
    for d, ds, fs in os.walk(root):
        ds[:] = sorted(x for x in ds if x not in SKIP_DIRS)
        for f in sorted(fs):
            if f in SKIP_NAMES or f.endswith(".pyc"):
                continue
            p = os.path.join(d, f)
            if os.path.isfile(p):
                files[os.path.relpath(p, root)] = file_sha(p)
    if not files:
        raise ProvenanceError("missing", f"基盤モデルのフォルダが空: {root}")
    files = dict(sorted(files.items()))
    return {"dir": root, "sha256": sha_bytes(canon(files)), "n_files": len(files), "files": files}


def adapter_fingerprint(adapter_dir) -> dict:
    ad = os.path.abspath(adapter_dir)
    out = {"dir": ad}
    for key, name in (("adapters_sha256", "adapters.safetensors"), ("config_sha256", "adapter_config.json")):
        p = os.path.join(ad, name)
        if not os.path.isfile(p):
            raise ProvenanceError("missing", f"adapter に {name} が無い: {ad}")
        out[key] = file_sha(p)
    return out


def code_shas(root=ROOT) -> dict:
    out = {}
    for rel in INFERENCE_CODE:
        p = os.path.join(root, rel)
        out[rel] = file_sha(p) if os.path.exists(p) else None
    return out


def _version(name):
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover
        return None
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def inference_conditions(student, max_tokens) -> dict:
    """予測の条件。基準と候補で同じでなければ比べない。"""
    prompt = getattr(student, "prompt", None)
    cfg = getattr(prompt, "cfg", None)
    if isinstance(cfg, dict):
        cfg = {k: v for k, v in cfg.items() if k != "_config_dir"}  # 場所は model の指紋で見る
    labels = getattr(student, "label_ids", None)
    pix = [getattr(student, "min_pixels", None), getattr(student, "max_pixels", None)]
    return {"reader": "h2o_eval.run", "repeat_cache": False, "blank_dir": None,
            "max_tokens": int(max_tokens) if max_tokens else None,
            "serve_config_sha256": sha_bytes(canon(cfg)) if cfg is not None else None,
            "label_ids": {str(k): int(v) for k, v in labels.items()} if isinstance(labels, dict) else None,
            "pixels": pix if any(x is not None for x in pix) else None,
            "code_sha256": code_shas(), "versions": {k: _version(k) for k in VERSIONED},
            "python": platform.python_version()}


# ---------------------------------------------------------------- 予測と書き出し
def predict_records(student, rows, max_tokens=None, log_every=0) -> list:
    """h2o_eval.run（本番と同じ読み出し）で予測し、予測ファイルの行にする。入力の指紋（row_sha256・prompt など）も残す。"""
    from .h2o_eval import run

    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids) or any(i is None for i in ids):
        raise ProvenanceError("mismatch", "入力の行の id が欠けているか重複している")
    out = []
    for rec in run(student, rows, max_tokens=max_tokens, log_every=log_every):
        row = rec["row"]
        o = {"id": row["id"], "row_sha256": row_sha(row), "n_tokens": rec.get("n_tokens"),
             "names": rec.get("names"), "labels": rec.get("labels"), "prompt": rec.get("prompt")}
        if "p" in rec:
            o["p"] = [float(x) for x in rec["p"]]
        else:
            o["skipped"] = rec.get("skipped") or "unknown"
        out.append(o)
    return out


def build_manifest(pred_rows, *, model_fp, adapter_fp, inference, splits, sources, simulated, student_kind) -> dict:
    return {"schema": PROV_SCHEMA, "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "simulated": bool(simulated), "student": str(student_kind),
            "model": {k: model_fp[k] for k in ("dir", "sha256", "n_files", "files")},
            "adapter": adapter_fp, "inference": inference,
            "input": {"splits": list(splits), "sources": dict(sorted(sources.items())), "n_rows": len(pred_rows),
                      "rows_sha256": rows_digest((r["id"], r["row_sha256"]) for r in pred_rows)}}


def prov_path(pred_path) -> str:
    return str(pred_path) + PROV_SUFFIX


def write_prediction(out_path, pred_rows, manifest) -> dict:
    """予測と出どころの記録を書く（どちらかが既にあれば書かない）。予測ファイルの sha256 を記録に入れてから閉じる。"""
    out_path = os.path.abspath(out_path)
    mp = prov_path(out_path)
    for p in (out_path, mp):
        if os.path.exists(p):
            raise FileExistsError(f"{p} は既にある（上書きしない）")
    tmp = f"{out_path}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in pred_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    man = dict(manifest)
    man["output"] = {"file": os.path.basename(out_path), "sha256": file_sha(tmp), "rows": len(pred_rows),
                     "predicted": sum(1 for r in pred_rows if "p" in r),
                     "skipped": sum(1 for r in pred_rows if "p" not in r)}
    man.pop("manifest_sha256", None)
    man["manifest_sha256"] = sha_bytes(canon(man))
    mtmp = f"{mp}.tmp-{os.getpid()}"
    with open(mtmp, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)
    os.replace(mtmp, mp)
    return man


def predict_to_file(student, rows, out_path, *, model_dir, adapter_dir=None, max_tokens=None, splits=(), sources=None,
                    simulated=None, log_every=0) -> dict:
    """予測して、予測と出どころの記録を書く。simulated を省くと、本物の H2OStudent でなければ模擬とみなす。"""
    if os.path.exists(out_path) or os.path.exists(prov_path(out_path)):
        raise FileExistsError(f"{out_path}（か {prov_path(out_path)}）は既にある（上書きしない）")
    model_fp = model_fingerprint(model_dir)
    adapter_fp = adapter_fingerprint(adapter_dir) if adapter_dir else None
    kind = f"{type(student).__module__}.{type(student).__qualname__}"
    if simulated is None:
        simulated = kind != "jevdistill.h2o_student.H2OStudent"
    inf = inference_conditions(student, max_tokens)
    pred_rows = predict_records(student, rows, max_tokens=max_tokens, log_every=log_every)
    # 予測の間に基盤・adapter が差し替わっていないこと（前後で同じ指紋）
    if model_fingerprint(model_dir)["sha256"] != model_fp["sha256"]:
        raise ProvenanceError("mismatch", "予測の間に基盤モデルのファイルが変わった")
    if adapter_dir and adapter_fingerprint(adapter_dir) != adapter_fp:
        raise ProvenanceError("mismatch", "予測の間に adapter のファイルが変わった")
    man = build_manifest(pred_rows, model_fp=model_fp, adapter_fp=adapter_fp, inference=inf, splits=splits,
                         sources=sources or {}, simulated=simulated, student_kind=kind)
    return write_prediction(out_path, pred_rows, man)


# ---------------------------------------------------------------- 照合
def load_verified(pred_path, manifest_path=None):
    """予測と出どころの記録を読み、記録どおりの中身か確かめる。戻り (manifest, pred_rows)。

    記録が無い → missing、形式が違う → old_format、中身・記録の書き換え → tampered。"""
    mp = manifest_path or prov_path(pred_path)
    if not os.path.exists(mp):
        raise ProvenanceError("missing", f"予測の出どころの記録が無い: {mp}（古い形式か模擬の予測。"
                                         "scripts/predict_lora_synth.py で作り直す）")
    try:
        with open(mp, encoding="utf-8") as f:
            man = json.load(f)
    except (OSError, ValueError) as e:
        raise ProvenanceError("tampered", f"出どころの記録を読めない: {mp}（{e}）") from e
    if not isinstance(man, dict) or man.get("schema") != PROV_SCHEMA:
        raise ProvenanceError("old_format", f"出どころの記録の形式が違う: {man.get('schema') if isinstance(man, dict) else type(man)}"
                                            f"（今は {PROV_SCHEMA}。作り直す）")
    body = {k: v for k, v in man.items() if k != "manifest_sha256"}
    if sha_bytes(canon(body)) != man.get("manifest_sha256"):
        raise ProvenanceError("tampered", f"出どころの記録の指紋が合わない（書き換えられた）: {mp}")
    out = man.get("output") or {}
    if not os.path.exists(pred_path):
        raise ProvenanceError("missing", f"予測ファイルが無い: {pred_path}")
    if file_sha(pred_path) != out.get("sha256"):
        raise ProvenanceError("tampered", f"予測ファイルの sha256 が記録と違う（書き換えか別の予測）: {pred_path}")
    rows = []
    with open(pred_path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    if len(rows) != out.get("rows") or len(rows) != (man.get("input") or {}).get("n_rows"):
        raise ProvenanceError("tampered", "予測の行数が記録と違う")
    if any("row_sha256" not in r or "id" not in r for r in rows):
        raise ProvenanceError("old_format", "予測の行に id / row_sha256 が無い（古い形式）")
    ids = [str(r["id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise ProvenanceError("tampered", "予測の id が重複している")
    if rows_digest((r["id"], r["row_sha256"]) for r in rows) != man["input"].get("rows_sha256"):
        raise ProvenanceError("tampered", "予測の行の入力の指紋が記録と違う")
    return man, rows


def check_against(man, pred_rows, *, expected_rows, model_sha256, adapter, forbid_ids=(), forbid_splits=("eval",)):
    """記録が「このモデル・この入力」の予測であるか。食い違いの一覧を返す（空なら一致）。

    adapter: None（元の 8bit）か {"adapters_sha256", "config_sha256"（あれば）, "dir"（あれば）}。"""
    bad = []
    if (man.get("model") or {}).get("sha256") != model_sha256:
        bad.append(f"基盤モデルの指紋が違う（予測 {str((man.get('model') or {}).get('sha256'))[:12]} ≠ 期待 {str(model_sha256)[:12]}）")
    got = man.get("adapter")
    if adapter is None:
        if got is not None:
            bad.append(f"元の 8bit の予測のはずが adapter つき（{got.get('dir')}）")
    elif got is None:
        bad.append("adapter の予測のはずが元の 8bit の予測")
    else:
        if got.get("adapters_sha256") != adapter.get("adapters_sha256"):
            bad.append(f"adapters.safetensors の sha256 が違う（予測 {str(got.get('adapters_sha256'))[:12]} ≠ 期待 "
                       f"{str(adapter.get('adapters_sha256'))[:12]}。別の候補の予測）")
        if adapter.get("config_sha256") and got.get("config_sha256") != adapter["config_sha256"]:
            bad.append("adapter_config.json の sha256 が違う")
        if adapter.get("dir") and os.path.abspath(got.get("dir") or "") != os.path.abspath(adapter["dir"]):
            bad.append(f"adapter の場所が違う（{got.get('dir')} ≠ {adapter['dir']}）")
    splits = set((man.get("input") or {}).get("splits") or ())
    if splits & set(forbid_splits):
        bad.append(f"予測の入力に {sorted(splits & set(forbid_splits))} の分割が入っている")
    exp = {str(r["id"]): row_sha(r) for r in expected_rows}
    got_ids = {str(r["id"]): r["row_sha256"] for r in pred_rows}
    fid = sorted(set(got_ids) & {str(x) for x in forbid_ids})
    if fid:
        bad.append(f"使ってはいけない id の予測が {len(fid)} 件（例 {fid[:3]}）")
    extra = sorted(set(got_ids) - set(exp) - set(fid))
    if extra:
        bad.append(f"期待した入力に無い id の予測が {len(extra)} 件（例 {extra[:3]}）")
    lack = sorted(set(exp) - set(got_ids))
    if lack:
        bad.append(f"期待した入力の予測が {len(lack)}/{len(exp)} 件欠けている（例 {lack[:3]}）")
    diff = sorted(i for i in set(exp) & set(got_ids) if exp[i] != got_ids[i])
    if diff:
        bad.append(f"同じ id で入力の中身が違う行が {len(diff)} 件（例 {diff[:3]}。古いデータセットの予測）")
    return bad


def same_inference(a, b) -> list:
    """2 つの記録の推論条件の違い（空なら同じ）。"""
    ia, ib = a.get("inference") or {}, b.get("inference") or {}
    return sorted(k for k in set(ia) | set(ib) if ia.get(k) != ib.get(k))


def same_prompts(rows_a, rows_b) -> list:
    """同じ id の行で、モデルに渡した入力（prompt のトークン列の指紋・候補名・ラベル）が違う id。"""
    ka = {str(r["id"]): (r.get("prompt"), r.get("names"), r.get("labels")) for r in rows_a}
    kb = {str(r["id"]): (r.get("prompt"), r.get("names"), r.get("labels")) for r in rows_b}
    return sorted(i for i in set(ka) & set(kb) if ka[i] != kb[i])
