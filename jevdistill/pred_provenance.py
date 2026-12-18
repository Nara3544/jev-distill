"""予測ファイル（lora-synth の予測 JSONL）の出どころの記録と照合。mlx も torch も import しない。ネットワークに出ない。

scripts/predict_lora_synth.py が予測と一緒に `<予測>.prov.json`（出どころの記録）を書き、improvement_cycle が受け取るときに
照合する。ファイルの更新時刻（mtime）には頼らない。記録して照合するもの:

  model      … 基盤モデルのフォルダの全ファイルの sha256（重み・設定・トークナイザー・shim・serve_config）と、その要約の指紋
  adapter    … adapters.safetensors と adapter_config.json の sha256（元の 8bit なら null）
  inference  … 読み出し方（h2o_eval.run・repeat_cache・白紙対照なし）、max_tokens、serve_config の指紋（温度・ラベル・
               テンプレート）、ラベルのトークン、画素の範囲、推論のコードの sha256、ライブラリの版、Python の版
  input      … 分割、元のファイルの sha256、行数、行ごとの内容の sha256 を並べた指紋（予測の各行にも row_sha256 を書く）、
               予測の直前に image_sha256 と照合した画像の枚数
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
import math
import os
import platform
import re

PROV_SCHEMA = "lora-synth-pred-prov-v1"
PROV_SUFFIX = ".prov.json"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 予測の結果を左右するコード（synth_score.py は使わない: 読み出しは h2o_eval.run を直接呼ぶ）
INFERENCE_CODE = ("scripts/predict_lora_synth.py", "jevdistill/pred_provenance.py", "jevdistill/h2o_eval.py",
                  "jevdistill/h2o_student.py", "jevdistill/h2o_prompt.py", "jevdistill/feature_cache.py",
                  "jevdistill/vision_disk_cache.py")
VERSIONED = ("mlx", "mlx-vlm", "mlx-lm", "transformers", "Pillow", "numpy")
SKIP_NAMES = {".DS_Store"}
SKIP_DIRS = {"__pycache__", ".cache"}  # .cache/huggingface はダウンロードの lock と metadata（モデルの中身ではない）
REAL_STUDENT = "jevdistill.h2o_student.H2OStudent"
READER = "h2o_eval.run"
INFERENCE_KEYS = frozenset({"reader", "repeat_cache", "blank_dir", "max_tokens", "serve_config_sha256", "label_ids", "pixels",
                            "code_sha256", "versions", "python"})
MANIFEST_KEYS = frozenset({"schema", "created", "simulated", "student", "model", "adapter", "inference", "input", "output",
                           "manifest_sha256"})
P_SUM_TOL = 1e-3
_HEX = re.compile(r"[0-9a-f]{64}")


class ProvenanceError(Exception):
    """予測を受け付けない理由。kind: missing / old_format / tampered / mismatch"""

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
    """基盤モデルのフォルダの全ファイル（__pycache__・.cache・.DS_Store を除く。.h2o_revision は含む）の sha256。"""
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
    return {"reader": READER, "repeat_cache": False, "blank_dir": None,
            "max_tokens": int(max_tokens) if max_tokens else None,
            "serve_config_sha256": sha_bytes(canon(cfg)) if cfg is not None else None,
            "label_ids": {str(k): int(v) for k, v in labels.items()} if isinstance(labels, dict) else None,
            "pixels": pix if any(x is not None for x in pix) else None,
            "code_sha256": code_shas(), "versions": {k: _version(k) for k in VERSIONED},
            "python": platform.python_version()}


def serve_config_sha(model_dir):
    """基盤の serve_config.json の指紋（inference_conditions の serve_config_sha256 と同じ計算）。無ければ None。"""
    p = os.path.join(model_dir, "serve_config.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return sha_bytes(canon(json.load(f)))


def verify_images(rows) -> int:
    """行の画像が、行に書かれた image_sha256 のとおりか（予測の直前に見る）。戻り: 照合した枚数。"""
    n, seen = 0, {}
    for r in rows:
        imgs, shas = r.get("images") or [], r.get("image_sha256") or []
        if len(imgs) != len(shas):
            raise ProvenanceError("mismatch", f"{r.get('id')}: images と image_sha256 の数が違う")
        for p, want in zip(imgs, shas):
            fp = p if os.path.isabs(p) else os.path.join(ROOT, p)  # h2o_student.resolve と同じ
            if fp not in seen:
                if not os.path.isfile(fp):
                    raise ProvenanceError("missing", f"{r.get('id')}: 画像が無い {p}")
                seen[fp] = file_sha(fp)
            if seen[fp] != want:
                raise ProvenanceError("mismatch", f"{r.get('id')}: 画像の中身が image_sha256 と違う {p}")
            n += 1
    return n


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


def build_manifest(pred_rows, *, model_fp, adapter_fp, inference, splits, sources, simulated, student_kind,
                   images_verified=0) -> dict:
    return {"schema": PROV_SCHEMA, "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "simulated": bool(simulated), "student": str(student_kind),
            "model": {k: model_fp[k] for k in ("dir", "sha256", "n_files", "files")},
            "adapter": adapter_fp, "inference": inference,
            "input": {"splits": list(splits), "sources": dict(sorted(sources.items())), "n_rows": len(pred_rows),
                      "images_verified": int(images_verified),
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


def fingerprint_inputs(model_dir, adapter_dir=None):
    """(model_fp, adapter_fp)。モデルを読む前に取り、predict_to_file に before として渡す（読む間の差し替えも見つかる）。"""
    return model_fingerprint(model_dir), adapter_fingerprint(adapter_dir) if adapter_dir else None


def predict_to_file(student, rows, out_path, *, model_dir, adapter_dir=None, max_tokens=None, splits=(), sources=None,
                    before=None, log_every=0) -> dict:
    """予測して、予測と出どころの記録を書く。simulated は生徒の型で決まる（本物の H2OStudent でなければ必ず true）。"""
    if os.path.exists(out_path) or os.path.exists(prov_path(out_path)):
        raise FileExistsError(f"{out_path}（か {prov_path(out_path)}）は既にある（上書きしない）")
    sd = getattr(student, "model_dir", None)
    if sd is not None and os.path.realpath(sd) != os.path.realpath(model_dir):
        raise ProvenanceError("mismatch", f"読み込んだ基盤 {sd} と記録する基盤 {model_dir} が違う")
    model_fp, adapter_fp = before or fingerprint_inputs(model_dir, adapter_dir)
    kind = f"{type(student).__module__}.{type(student).__qualname__}"
    inf = inference_conditions(student, max_tokens)
    n_img = verify_images(rows)
    pred_rows = predict_records(student, rows, max_tokens=max_tokens, log_every=log_every)
    # 予測の間に基盤・adapter・画像・コードが差し替わっていないこと（前後で同じ指紋）
    m2, a2 = fingerprint_inputs(model_dir, adapter_dir)
    if m2 != model_fp:
        raise ProvenanceError("mismatch", "予測の間に基盤モデルのファイルが変わった")
    if a2 != adapter_fp:
        raise ProvenanceError("mismatch", "予測の間に adapter のファイルが変わった")
    verify_images(rows)
    if code_shas() != inf["code_sha256"]:
        raise ProvenanceError("mismatch", "予測の間に推論のコードが変わった")
    man = build_manifest(pred_rows, model_fp=model_fp, adapter_fp=adapter_fp, inference=inf, splits=splits,
                         sources=sources or {}, simulated=kind != REAL_STUDENT, student_kind=kind, images_verified=n_img)
    return write_prediction(out_path, pred_rows, man)


# ---------------------------------------------------------------- 照合
def _hex(x) -> bool:
    return isinstance(x, str) and _HEX.fullmatch(x) is not None


def _shape_errors(man) -> list:
    """記録に要る欄がそろい、型が合い、中で食い違っていないか。欄を落とした記録を「違いなし」と読まないため。"""
    bad = []
    if set(man) != MANIFEST_KEYS:
        return [f"欄が違う（不足 {sorted(MANIFEST_KEYS - set(man))}・余分 {sorted(set(man) - MANIFEST_KEYS)}）"]
    if not isinstance(man["simulated"], bool):
        bad.append("simulated が true / false でない")
    elif man["simulated"] != (man["student"] != REAL_STUDENT):
        bad.append(f"simulated={man['simulated']} と生徒 {man['student']} が食い違う")
    for k in ("model", "inference", "input", "output"):
        if not isinstance(man[k], dict):
            return bad + [f"{k} が無い"]
    m, inf, inp, out = man["model"], man["inference"], man["input"], man["output"]
    files = m.get("files")
    if not isinstance(files, dict) or not files or sha_bytes(canon(files)) != m.get("sha256") or m.get("n_files") != len(files):
        bad.append("model の指紋が files と合わない")
    ad = man["adapter"]
    if ad is not None and not (isinstance(ad, dict) and _hex(ad.get("adapters_sha256")) and _hex(ad.get("config_sha256"))
                               and isinstance(ad.get("dir"), str)):
        bad.append("adapter の指紋がそろっていない")
    if set(inf) != INFERENCE_KEYS:
        bad.append(f"inference の欄が違う（不足 {sorted(INFERENCE_KEYS - set(inf))}）")
    elif not isinstance(inf["code_sha256"], dict) or not isinstance(inf["versions"], dict):
        bad.append("inference の code_sha256 / versions が無い")
    if not isinstance(inp.get("splits"), list) or not isinstance(inp.get("sources"), dict) or not _hex(inp.get("rows_sha256")) \
            or not isinstance(inp.get("images_verified"), int):
        bad.append("input の欄がそろっていない")
    if not _hex(out.get("sha256")):
        bad.append("output の sha256 が無い")
    return bad


def _row_errors(r) -> str | None:
    """予測の 1 行の形。p は有限・非負・合計 1、飛ばした行は p を持たない。"""
    if not isinstance(r, dict) or "id" not in r or not _hex(r.get("row_sha256")) or not _hex(r.get("prompt")):
        return "id / row_sha256 / prompt が無い"
    if ("p" in r) == ("skipped" in r) or "answer" in r:
        return "p と skipped のどちらか 1 つだけを持つはず"
    if "p" in r:
        p = r["p"]
        if not isinstance(p, list) or len(p) < 2 or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in p):
            return "p が数の並びでない"
        if any(not math.isfinite(x) or x < 0 for x in p) or abs(sum(p) - 1) > P_SUM_TOL:
            return "p が確率でない（負・非数・合計が 1 でない）"
    return None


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
    shape = _shape_errors(man)
    if shape:
        raise ProvenanceError("old_format", f"出どころの記録がそろっていない: {' / '.join(shape[:4])}（作り直す）")
    out = man["output"]
    if not os.path.exists(pred_path):
        raise ProvenanceError("missing", f"予測ファイルが無い: {pred_path}")
    with open(pred_path, "rb") as f:  # 照合した中身そのものを読む（読み直さない）
        raw = f.read()
    if sha_bytes(raw) != out["sha256"]:
        raise ProvenanceError("tampered", f"予測ファイルの sha256 が記録と違う（書き換えか別の予測）: {pred_path}")
    try:
        rows = [json.loads(ln) for ln in raw.decode("utf-8").split("\n") if ln.strip()]
    except ValueError as e:
        raise ProvenanceError("old_format", f"予測ファイルを読めない: {pred_path}（{e}）") from e
    for i, r in enumerate(rows):
        e = _row_errors(r)
        if e:
            raise ProvenanceError("old_format", f"予測の {i + 1} 行目: {e}")
    n_p = sum(1 for r in rows if "p" in r)
    if not len(rows) == out.get("rows") == man["input"].get("n_rows") or n_p != out.get("predicted") \
            or len(rows) - n_p != out.get("skipped"):
        raise ProvenanceError("tampered", "予測の行数が記録と違う")
    ids = [str(r["id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise ProvenanceError("tampered", "予測の id が重複している")
    if rows_digest((r["id"], r["row_sha256"]) for r in rows) != man["input"]["rows_sha256"]:
        raise ProvenanceError("tampered", "予測の行の入力の指紋が記録と違う")
    return man, rows


def check_inference(man, *, model_dir, max_tokens) -> list:
    """推論の条件が、決めた条件（本番の読み出し・max_tokens・基盤の serve_config・今の推論コード）か。違いの一覧を返す。"""
    inf, bad = man["inference"], []
    for k, want in (("reader", READER), ("repeat_cache", False), ("blank_dir", None), ("max_tokens", max_tokens),
                    ("serve_config_sha256", serve_config_sha(model_dir))):
        if inf[k] != want:
            bad.append(f"推論の条件 {k} が違う（予測 {str(inf[k])[:16]} ≠ 期待 {str(want)[:16]}）")
    cur = code_shas()
    diff = sorted(k for k in set(cur) | set(inf["code_sha256"]) if cur.get(k) != inf["code_sha256"].get(k))
    if diff:
        bad.append(f"推論のコードが予測のときと違う: {diff}（予測を作り直す）")
    if not man["simulated"]:
        lack = [k for k in ("serve_config_sha256", "label_ids", "pixels") if inf[k] is None]
        lack += [k for k, v in inf["code_sha256"].items() if v is None]
        if lack:
            bad.append(f"推論の条件の記録が欠けている: {lack}")
    return bad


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
    n_img = sum(len(r.get("images") or ()) for r in expected_rows)
    if (man.get("input") or {}).get("images_verified") != n_img:
        bad.append(f"照合した画像の枚数が違う（予測 {(man.get('input') or {}).get('images_verified')} ≠ 期待 {n_img}）")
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
    n_opt = {str(r["id"]): len(r["gold"]) for r in expected_rows}
    short = sorted(str(r["id"]) for r in pred_rows if "p" in r and len(r["p"]) != n_opt.get(str(r["id"]), len(r["p"])))
    if short:
        bad.append(f"確率の数が選択肢の数と違う行が {len(short)} 件（例 {short[:3]}）")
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
