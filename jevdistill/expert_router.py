"""単一の H2O 基盤に専門 LoRA（画像・操作・日本語）を登録し、入力ごとに 1 つだけ選んで推論する。

image_route.py と同じく「基盤モデルは 1 つ、LoRA の線形層だけを差し替える」方式。違いは次のとおり。

- 登録簿（state_dir/registry.json）で専門ごとに「有効な LoRA」を 1 つだけ持つ。候補は自動改善担当から
  JSON で受け取るが、人が `approve` で sha256 を打ち込んで明示承認するまで有効にならない。
- 選択は明示タスク（呼び出し側の引数）か、入力の中身（画像の有無と問いの文字）だけで決める。
  正解・教師分布・評価タグ（gold / target / ref / values / tag / source / family / template / id など）は読まない。
- 未登録・曖昧・読み込み失敗のときは元モデル（LoRA なし）で答える。
- 読み込みのたびに sha256 と互換性を検査し、常駐する LoRA の合計バイト数に上限を設ける。
- 切り替えの途中で失敗したら全層を元の線形層に戻す。戻せなければ以後の推論を拒む。

モデルに触る部分は Backend に分けた。MLXBackend だけが mlx / mlx_vlm を import する（遅延）。
このモジュール自体は標準ライブラリだけで動き、CPU のモックでテストできる。
"""
from __future__ import annotations

import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import struct
import threading
import unicodedata
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field

SCHEMA_VERSION = 1
EXPERTS = ("image", "operation", "ja")
BASE = "base"
ADAPTER_FILE = "adapters.safetensors"
CONFIG_FILE = "adapter_config.json"
CANDIDATE_KEYS = frozenset({"schema_version", "expert", "adapter_dir", "adapter_sha256", "status"})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# h2o_student.LORA_KEYS_DEFAULT と同じ（mlx を import しないために写す。テストで一致を確かめる）
ALLOWED_LORA_KEYS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_TENSOR_RE = re.compile(r"^language_model\.model\.layers\.(\d+)\.([a-z_.]+)\.(lora_a|lora_b)$")
_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
MAX_CONFIG_BYTES = 1 << 20
MAX_HEADER_BYTES = 16 << 20
DEFAULT_MAX_ADAPTER_BYTES = 1 << 30

# 入力のうち選択に使ってよい欄（これ以外は読まない）
ROUTING_FIELDS = ("images", "state", "question", "options", "q")
# 操作の合図は「問い」（question と q.instructions）だけで探す。状況文（メール本文など）の
# 「入力してください」で操作扱いにしないため。一般語に反応しないよう、UI の文脈がある語に絞る。
_UI_NOUN = r"(?:button|icon|link|menu|tab|checkbox|check box|field|key|toggle|dropdown)"
_OP_PATTERNS = [re.compile(p) for p in (
    r"クリック", r"タップ", r"押下", r"押す", r"押して", r"スクロール", r"ドラッグ",
    r"キー入力", r"入力欄", r"入力して", r"入力する", r"ショートカット", r"カーソル", r"ホバー", r"スワイプ",
    r"(?:画面|マウス|キーボード|アプリ|ブラウザ|ウィンドウ)(?:を|の|で)?操作",
)] + [re.compile(p, re.I) for p in (
    r"\bdouble[- ]?click", r"\b(?:click|tap|press|select)\w*\b.{0,30}\b" + _UI_NOUN + r"s?\b",
    r"\b" + _UI_NOUN + r"s?\b.{0,30}\b(?:click|tap|press)\w*", r"\bscroll (?:up|down|to)\b",
    r"\bdrag and drop\b", r"\btype (?:in|into) the\b", r"\bhover over\b", r"\bkeyboard shortcut",
)]
JA_MIN_KANA = 2
JA_MIN_RATIO = 0.5


class RouterError(Exception):
    """登録簿・候補・承認の操作の誤り。"""


class AdapterError(RouterError):
    """LoRA の検証・互換性・読み込みの失敗。"""


class RouterBusy(RouterError):
    """同時に待てる要求の上限を超えた。"""


class RouterBroken(RouterError):
    """切り替えに失敗し、元モデルへの復元も確かめられなかった。"""


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------- ファイルと検査
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _regular_file(path, label):
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise AdapterError(f"{label} がありません: {path}") from None
    import stat as _stat
    if not _stat.S_ISREG(st.st_mode):
        raise AdapterError(f"{label} が通常のファイルではありません（シンボリックリンク等は不可）: {path}")
    return st


def _base_layer_count(model_dir):
    try:
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return None
    n = (cfg.get("text_config") or cfg).get("num_hidden_layers")
    return n if isinstance(n, int) and n > 0 else None


def base_identity(model_dir, root=ROOT):
    """adapter_config.json と同じ書き方の基盤の身元（save_adapters と同じ相対パスと .h2o_revision）。"""
    model_dir = os.path.abspath(model_dir)
    try:
        with open(os.path.join(model_dir, ".h2o_revision"), encoding="utf-8") as f:
            rev = f.read().strip()
    except OSError:
        rev = ""
    if not rev:
        raise RouterError(f"基盤の .h2o_revision が読めません: {model_dir}")
    return {"base_model_dir": os.path.normpath(os.path.relpath(model_dir, root)), "base_revision": rev,
            "num_layers": _base_layer_count(model_dir)}


def load_adapter_config(path):
    st = _regular_file(path, CONFIG_FILE)
    if st.st_size > MAX_CONFIG_BYTES:
        raise AdapterError(f"{CONFIG_FILE} が大きすぎます: {st.st_size} bytes")
    with open(path, "rb") as f:
        raw = f.read()
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise AdapterError(f"{CONFIG_FILE} が JSON ではありません: {e}") from None
    if not isinstance(cfg, dict) or not isinstance(cfg.get("lora"), dict):
        raise AdapterError(f"{CONFIG_FILE} に lora がありません")
    lc = cfg["lora"]
    rank, scale, keys, layers, n = (lc.get(k) for k in ("rank", "scale", "keys", "layers", "n_modules"))
    if not (isinstance(rank, int) and not isinstance(rank, bool) and 1 <= rank <= 1024):
        raise AdapterError(f"lora.rank が不正です: {rank!r}")
    if not (isinstance(scale, (int, float)) and not isinstance(scale, bool) and math.isfinite(scale)):
        raise AdapterError(f"lora.scale が不正です: {scale!r}")
    if not (isinstance(keys, list) and keys and all(isinstance(k, str) for k in keys) and len(set(keys)) == len(keys)):
        raise AdapterError("lora.keys が不正です")
    bad = sorted(set(keys) - set(ALLOWED_LORA_KEYS))
    if bad:
        raise AdapterError(f"lora.keys に未知の層があります: {bad}")
    if not (isinstance(layers, list) and layers and len(set(layers)) == len(layers)
            and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in layers)):
        raise AdapterError("lora.layers が不正です")
    if not (isinstance(n, int) and not isinstance(n, bool) and n > 0):
        raise AdapterError(f"lora.n_modules が不正です: {n!r}")
    return cfg, hashlib.sha256(raw).hexdigest()


def read_safetensors_header(path):
    """重みは読まずに見出し（JSON）だけ読み、各テンソルの dtype・形・位置が矛盾しないか確かめる。"""
    st = _regular_file(path, ADAPTER_FILE)
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise AdapterError("safetensors が短すぎます")
        (n,) = struct.unpack("<Q", head)
        if n <= 0 or n > MAX_HEADER_BYTES or 8 + n > st.st_size:
            raise AdapterError(f"safetensors の見出しの長さが不正です: {n}")
        try:
            header = json.loads(f.read(n).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise AdapterError("safetensors の見出しが JSON ではありません") from None
    if not isinstance(header, dict):
        raise AdapterError("safetensors の見出しが不正です")
    data_len = st.st_size - 8 - n
    tensors, spans = {}, []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise AdapterError(f"テンソル {name} の情報が不正です")
        dtype, shape, off = info.get("dtype"), info.get("shape"), info.get("data_offsets")
        if dtype not in _DTYPE_BYTES:
            raise AdapterError(f"テンソル {name} の dtype が対象外です: {dtype}")
        if not (isinstance(shape, list) and all(isinstance(d, int) and d >= 0 for d in shape)):
            raise AdapterError(f"テンソル {name} の形が不正です")
        if not (isinstance(off, list) and len(off) == 2 and all(isinstance(o, int) for o in off)
                and 0 <= off[0] <= off[1] <= data_len):
            raise AdapterError(f"テンソル {name} の位置が不正です")
        if off[1] - off[0] != math.prod(shape) * _DTYPE_BYTES[dtype]:
            raise AdapterError(f"テンソル {name} の大きさが形と合いません")
        tensors[name] = {"dtype": dtype, "shape": shape, "nbytes": off[1] - off[0]}
        spans.append(tuple(off))
    spans.sort()
    for (a0, a1), (b0, _) in zip(spans, spans[1:]):
        if b0 < a1:
            raise AdapterError("safetensors のテンソルが重なっています")
    return tensors


def check_adapter(adapter_path, cfg, base):
    """LoRA の中身と adapter_config.json と基盤の身元が噛み合うか。戻り値はテンソルの合計バイト数。"""
    if cfg.get("base_revision") != base["base_revision"]:
        raise AdapterError(f"基盤の版が違います: adapter={cfg.get('base_revision')!r} base={base['base_revision']!r}")
    got_dir = cfg.get("base_model_dir")
    if not isinstance(got_dir, str) or os.path.normpath(got_dir) != os.path.normpath(base["base_model_dir"]):
        raise AdapterError(f"基盤の場所が違います: adapter={got_dir!r} base={base['base_model_dir']!r}")
    lc = cfg["lora"]
    n_layers = base.get("num_layers")
    if n_layers and max(lc["layers"]) >= n_layers:
        raise AdapterError(f"lora.layers が基盤の層数 {n_layers} を超えます")
    tensors = read_safetensors_header(adapter_path)
    pairs = {}
    for name, info in tensors.items():
        m = _TENSOR_RE.match(name)
        if not m:
            raise AdapterError(f"LoRA 以外のテンソルが入っています: {name}")
        layer, key, part = int(m.group(1)), m.group(2), m.group(3)
        if layer not in lc["layers"] or key not in lc["keys"]:
            raise AdapterError(f"adapter_config.json に無い層のテンソルです: {name}")
        if len(info["shape"]) != 2:
            raise AdapterError(f"{name} は 2 次元ではありません")
        pairs.setdefault((layer, key), {})[part] = info["shape"]
    rank = lc["rank"]
    for (layer, key), parts in pairs.items():
        if set(parts) != {"lora_a", "lora_b"}:
            raise AdapterError(f"lora_a と lora_b がそろっていません: 層 {layer} {key}")
        if parts["lora_a"][1] != rank or parts["lora_b"][0] != rank:
            raise AdapterError(f"rank が adapter_config.json と違います: 層 {layer} {key}")
    if len(pairs) != lc["n_modules"]:
        raise AdapterError(f"LoRA の層の数が違います: {len(pairs)} != n_modules {lc['n_modules']}")
    return sum(t["nbytes"] for t in tensors.values())


# ---------------------------------------------------------------------------- 候補の受け取り
def validate_candidate(obj):
    """自動改善担当からの候補 JSON を厳密に検査する（余分な欄・承認済みを名乗る候補も拒む）。"""
    if not isinstance(obj, dict):
        raise RouterError("候補は JSON のオブジェクトでなければなりません")
    if set(obj) != CANDIDATE_KEYS:
        raise RouterError(f"候補の欄が違います: 余分={sorted(set(obj) - CANDIDATE_KEYS)} 不足={sorted(CANDIDATE_KEYS - set(obj))}")
    if obj["schema_version"] != SCHEMA_VERSION or isinstance(obj["schema_version"], bool):
        raise RouterError(f"schema_version は {SCHEMA_VERSION} だけ受け付けます")
    if obj["expert"] not in EXPERTS:
        raise RouterError(f"expert は {'|'.join(EXPERTS)} のどれかです: {obj['expert']!r}")
    if obj["status"] != "candidate":
        raise RouterError("status は candidate だけ受け付けます（有効化は人の承認でのみ行う）")
    d = obj["adapter_dir"]
    if not isinstance(d, str) or not os.path.isabs(d) or ".." in d.split(os.sep) or os.path.normpath(d) != d.rstrip(os.sep):
        raise RouterError(f"adapter_dir は正規化された絶対パスでなければなりません: {d!r}")
    sha = obj["adapter_sha256"]
    if not isinstance(sha, str) or not _SHA_RE.match(sha):
        raise RouterError("adapter_sha256 は小文字 16 進 64 桁です")
    return dict(obj)


@contextlib.contextmanager
def _locked(path, exclusive):
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _atomic_write(path, data: bytes):
    d = os.path.dirname(path)
    tmp = os.path.join(d, f".{os.path.basename(path)}.{uuid.uuid4().hex}.tmp")
    with open(tmp, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _copy_hashing(src, dst):
    h = hashlib.sha256()
    fd = os.open(src, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as fi, open(dst, "xb") as fo:
        for block in iter(lambda: fi.read(1 << 20), b""):
            h.update(block)
            fo.write(block)
        fo.flush()
        os.fsync(fo.fileno())
    return h.hexdigest()


# ---------------------------------------------------------------------------- 登録簿
class Registry:
    """state_dir の登録簿。書き込みはファイルロック + 一時ファイルの置き換えで、履歴は追記だけ。

    state_dir/registry.json  専門ごとの active と、戻し先の stack、全エントリ
    state_dir/history.jsonl  submit / approve / reject / rollback / deactivate の記録（追記のみ）
    state_dir/store/<sha256>/ 受け取った LoRA の写し（元の場所が後で変わっても影響しない）
    """

    def __init__(self, state_dir, max_adapter_bytes=DEFAULT_MAX_ADAPTER_BYTES):
        self.state_dir = os.path.abspath(state_dir)
        self.path = os.path.join(self.state_dir, "registry.json")
        self.history_path = os.path.join(self.state_dir, "history.jsonl")
        self.store_dir = os.path.join(self.state_dir, "store")
        self.lock_path = os.path.join(self.state_dir, ".lock")
        self.max_adapter_bytes = int(max_adapter_bytes)
        self._tlock = threading.RLock()
        self._cache = None

    # -- 基本
    def exists(self):
        return os.path.isfile(self.path)

    def init(self, base):
        os.makedirs(self.store_dir, exist_ok=True)
        with self._tlock, _locked(self.lock_path, True):
            if self.exists():
                cur = self._read()
                if cur["base"] != base:
                    raise RouterError(f"既に別の基盤で初期化されています: {cur['base']}")
                return cur
            reg = {"schema_version": SCHEMA_VERSION, "generation": 0, "base": dict(base),
                   "experts": {e: {"active": None, "stack": []} for e in EXPERTS}, "entries": {}}
            self._write(reg, {"event": "init", "base": base})
            return reg

    def _read(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                reg = json.load(f)
        except FileNotFoundError:
            raise RouterError(f"登録簿がありません（先に init）: {self.path}") from None
        if reg.get("schema_version") != SCHEMA_VERSION:
            raise RouterError(f"登録簿の schema_version が違います: {reg.get('schema_version')}")
        return reg

    def _write(self, reg, event):
        reg["generation"] = int(reg.get("generation", 0)) + 1
        event = {"at": _now(), "generation": reg["generation"], **event}
        with open(self.history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        _atomic_write(self.path, json.dumps(reg, ensure_ascii=False, indent=1, sort_keys=True).encode("utf-8"))
        self._cache = None

    def snapshot(self):
        """読み取り専用の写し。同じ世代なら解析し直さない。"""
        with self._tlock:
            try:
                st = os.stat(self.path)
            except FileNotFoundError:
                raise RouterError(f"登録簿がありません（先に init）: {self.path}") from None
            sig = (st.st_mtime_ns, st.st_size, st.st_ino)
            if self._cache is None or self._cache[0] != sig:
                with _locked(self.lock_path, False):
                    self._cache = (sig, self._read())
            return json.loads(json.dumps(self._cache[1]))

    def history(self, expert=None, limit=None):
        out = []
        try:
            with open(self.history_path, encoding="utf-8") as f:
                for line in f:
                    ev = json.loads(line)
                    if expert is None or ev.get("expert") == expert:
                        out.append(ev)
        except FileNotFoundError:
            pass
        return out[-limit:] if limit else out

    def entry_paths(self, entry):
        d = os.path.join(self.store_dir, entry["adapter_sha256"])
        return os.path.join(d, ADAPTER_FILE), os.path.join(d, CONFIG_FILE)

    def verify_entry(self, entry, base):
        """写しの sha256・設定の sha256・互換性をもう一度確かめる。戻り値はテンソルの合計バイト数。"""
        apath, cpath = self.entry_paths(entry)
        got = sha256_file(apath) if os.path.isfile(apath) else None
        if got != entry["adapter_sha256"]:
            raise AdapterError(f"{entry['id']}: adapters.safetensors の sha256 が登録と違います（改ざん・破損）")
        cfg, csha = load_adapter_config(cpath)
        if csha != entry["config_sha256"]:
            raise AdapterError(f"{entry['id']}: adapter_config.json の sha256 が登録と違います")
        return check_adapter(apath, cfg, base)

    # -- 候補
    def submit(self, candidate, submitted_by="auto-improver"):
        cand = validate_candidate(candidate)
        src = os.path.realpath(cand["adapter_dir"])
        if not os.path.isdir(src):
            raise RouterError(f"adapter_dir がディレクトリではありません: {cand['adapter_dir']}")
        sa, sc = os.path.join(src, ADAPTER_FILE), os.path.join(src, CONFIG_FILE)
        st = _regular_file(sa, ADAPTER_FILE)
        if st.st_size > self.max_adapter_bytes:
            raise AdapterError(f"LoRA が大きすぎます: {st.st_size} > {self.max_adapter_bytes} bytes")
        _regular_file(sc, CONFIG_FILE)
        with self._tlock, _locked(self.lock_path, True):
            reg = self._read()
            for e in reg["entries"].values():
                if e["expert"] == cand["expert"] and e["adapter_sha256"] == cand["adapter_sha256"]:
                    return e, False
            final = os.path.join(self.store_dir, cand["adapter_sha256"])
            tmp = os.path.join(self.store_dir, f".incoming-{uuid.uuid4().hex}")
            os.makedirs(tmp)
            try:
                got = _copy_hashing(sa, os.path.join(tmp, ADAPTER_FILE))
                if got != cand["adapter_sha256"]:
                    raise AdapterError(f"adapters.safetensors の sha256 が候補と違います: 実際={got}")
                _copy_hashing(sc, os.path.join(tmp, CONFIG_FILE))
                cfg, csha = load_adapter_config(os.path.join(tmp, CONFIG_FILE))
                nbytes = check_adapter(os.path.join(tmp, ADAPTER_FILE), cfg, reg["base"])
                if os.path.isdir(final):
                    if sha256_file(os.path.join(final, ADAPTER_FILE)) != got:
                        raise AdapterError(f"保管庫の写しが壊れています: {final}")
                    shutil.rmtree(tmp)
                else:
                    os.rename(tmp, final)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
            entry = {
                "id": f"{cand['expert']}-{got[:12]}", "expert": cand["expert"], "status": "candidate",
                "adapter_sha256": got, "config_sha256": csha, "source_dir": cand["adapter_dir"],
                "tensor_bytes": nbytes, "lora": cfg["lora"], "base_revision": cfg["base_revision"],
                "submitted_at": _now(), "submitted_by": submitted_by,
            }
            if entry["id"] in reg["entries"]:
                entry["id"] = f"{entry['id']}-{uuid.uuid4().hex[:6]}"
            reg["entries"][entry["id"]] = entry
            self._write(reg, {"event": "submit", "expert": entry["expert"], "entry": entry["id"],
                              "adapter_sha256": got, "by": submitted_by})
            return entry, True

    # -- 人の操作
    @staticmethod
    def _need_approver(approver):
        if not isinstance(approver, str) or not approver.strip():
            raise RouterError("承認者の名前（--approver）が要ります")
        return approver.strip()

    def approve(self, entry_id, approver, confirm_sha256, note=""):
        """人の明示承認。sha256 の全桁を打ち込ませ、検証し直してから有効にする。"""
        approver = self._need_approver(approver)
        with self._tlock, _locked(self.lock_path, True):
            reg = self._read()
            e = reg["entries"].get(entry_id)
            if e is None:
                raise RouterError(f"候補がありません: {entry_id}")
            if e["status"] != "candidate":
                raise RouterError(f"{entry_id} は {e['status']} です（承認済みへ戻すのは rollback --to）")
            if confirm_sha256 != e["adapter_sha256"]:
                raise RouterError("確認用 sha256 が一致しません（全 64 桁を打ち込んでください）")
            self.verify_entry(e, reg["base"])
            slot = reg["experts"][e["expert"]]
            if slot["active"]:
                slot["stack"].append(slot["active"])
            prev, slot["active"] = slot["active"], entry_id
            e.update(status="approved", approved_by=approver, approved_at=_now(), note=note)
            self._write(reg, {"event": "approve", "expert": e["expert"], "entry": entry_id, "previous": prev,
                              "by": approver, "note": note})
            return e

    def reject(self, entry_id, approver, reason=""):
        approver = self._need_approver(approver)
        with self._tlock, _locked(self.lock_path, True):
            reg = self._read()
            e = reg["entries"].get(entry_id)
            if e is None or e["status"] != "candidate":
                raise RouterError(f"却下できる候補ではありません: {entry_id}")
            e.update(status="rejected", rejected_by=approver, rejected_at=_now(), reason=reason)
            self._write(reg, {"event": "reject", "expert": e["expert"], "entry": entry_id, "by": approver,
                              "reason": reason})
            return e

    def rollback(self, expert, approver, to=None):
        """一つ前の有効版（または --to の承認済み版）へ戻す。戻す先も検証し直す。"""
        approver = self._need_approver(approver)
        if expert not in EXPERTS:
            raise RouterError(f"未知の専門です: {expert}")
        with self._tlock, _locked(self.lock_path, True):
            reg = self._read()
            slot = reg["experts"][expert]
            if to is None:
                if not slot["stack"]:
                    raise RouterError(f"{expert} に戻し先がありません（元モデルへは deactivate）")
                target = slot["stack"][-1]
            else:
                target = to
                e = reg["entries"].get(target)
                if e is None or e["expert"] != expert or e["status"] != "approved":
                    raise RouterError(f"{target} は {expert} の承認済み版ではありません")
                if target == slot["active"]:
                    raise RouterError(f"{target} は既に有効です")
            self.verify_entry(reg["entries"][target], reg["base"])
            slot["stack"] = [x for x in slot["stack"] if x != target]
            prev, slot["active"] = slot["active"], target
            self._write(reg, {"event": "rollback", "expert": expert, "entry": target, "previous": prev,
                              "by": approver})
            return reg["entries"][target]

    def deactivate(self, expert, approver):
        """専門を外して元モデルで答えるようにする（今の版は stack に積み、rollback で戻せる）。"""
        approver = self._need_approver(approver)
        if expert not in EXPERTS:
            raise RouterError(f"未知の専門です: {expert}")
        with self._tlock, _locked(self.lock_path, True):
            reg = self._read()
            slot = reg["experts"][expert]
            if slot["active"] is None:
                raise RouterError(f"{expert} は既に元モデルです")
            prev = slot["active"]
            slot["stack"].append(prev)
            slot["active"] = None
            self._write(reg, {"event": "deactivate", "expert": expert, "previous": prev, "by": approver})

    def verify_all(self):
        reg = self.snapshot()
        out = {}
        for eid, e in reg["entries"].items():
            if e["status"] == "rejected":
                continue
            try:
                self.verify_entry(e, reg["base"])
                out[eid] = "ok"
            except RouterError as err:
                out[eid] = f"NG: {err}"
        return out


# ---------------------------------------------------------------------------- 選択
def routing_view(row):
    """選択に使う欄だけを取り出す。gold / target / tag などはここで捨てる。"""
    if not isinstance(row, dict):
        raise RouterError("入力は dict です")
    images = row.get("images") or []
    if not isinstance(images, (list, tuple)):
        images = [images]
    texts, ask = [], []

    def add(x, to_ask=False):
        if isinstance(x, str):
            texts.append(x)
            if to_ask:
                ask.append(x)
        elif isinstance(x, (list, tuple)):
            for y in x:
                add(y, to_ask)

    add(row.get("state"))
    add(row.get("question"), True)
    add(row.get("options"))
    q = row.get("q")
    if isinstance(q, dict):
        add(q.get("instructions"), True)
        crit = q.get("criteria")
        if isinstance(crit, dict):
            for k, v in crit.items():
                add(k)
                add(v)
    return {"n_images": len(images), "text": "\n".join(texts), "ask": "\n".join(ask)}


def text_features(text, ask=None):
    """ask は操作語を探す問いの文（省略時は text 全体）。"""
    kana = kanji = letters = 0
    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9D:
            kana += 1
        elif 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            kanji += 1
        if unicodedata.category(ch).startswith("L"):
            letters += 1
    op_hits = sorted({p.pattern for p in _OP_PATTERNS if p.search(text if ask is None else ask)})
    ratio = (kana + kanji) / letters if letters else 0.0
    return {"op_hits": op_hits, "kana": kana, "ja_ratio": round(ratio, 4),
            "is_ja": kana >= JA_MIN_KANA and ratio >= JA_MIN_RATIO}


@dataclass
class Decision:
    expert: str
    reason: str
    mode: str
    requested: str | None = None
    entry_id: str | None = None
    adapter_sha256: str | None = None
    features: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def auto_expert(view, feats, prefer=None):
    """入力だけから専門を 1 つ推す。(専門 or None, 理由)。

    画像と操作の合図が両方あれば曖昧として None（元モデル）。prefer に専門の優先順を渡したときだけ、
    その順で曖昧さを解く（既定は解かない）。"""
    has_image = view["n_images"] > 0
    op = bool(feats["op_hits"])
    if has_image and op:
        for ex in prefer or ():
            if ex in ("image", "operation"):
                return ex, f"auto:prefer_{ex}:image+operation"
        return None, "ambiguous:image+operation"
    if has_image:
        return "image", "auto:image_present"
    if op:
        return "operation", "auto:operation_words"
    if feats["is_ja"]:
        return "ja", "auto:japanese_text"
    if not view["text"].strip():
        return None, "no_match:empty"
    return None, "no_match"


def select(row, snapshot, task=None, prefer=None):
    """入力ごとに専門を 1 つ（または元モデル）選ぶ。snapshot は Registry.snapshot()。"""
    view = routing_view(row)
    feats = {"n_images": view["n_images"], **text_features(view["text"], view["ask"])}
    if task is not None:
        mode = "explicit"
        if task == BASE:
            return Decision(BASE, "explicit:base", mode, requested=task, features=feats)
        if task not in EXPERTS:
            return Decision(BASE, f"unregistered:{task}", mode, requested=task, features=feats)
        want, why = task, f"explicit:{task}"
    else:
        mode = "auto"
        want, why = auto_expert(view, feats, prefer)
        if want is None:
            return Decision(BASE, why, mode, features=feats)
    if want == "image" and view["n_images"] == 0:
        # image_route と同じく、画像の無い問いに画像 LoRA は掛けない
        return Decision(BASE, "incompatible:image_expert_needs_image", mode, requested=want, features=feats)
    active = snapshot["experts"][want]["active"]
    if active is None:
        return Decision(BASE, f"unregistered:{want}", mode, requested=want, features=feats)
    e = snapshot["entries"][active]
    return Decision(want, why, mode, requested=want, entry_id=active, adapter_sha256=e["adapter_sha256"], features=feats)


# ---------------------------------------------------------------------------- 推論
class Backend:
    """モデルに触る部分。ExpertRouter は内部の lock の中でだけ呼ぶ。"""

    def identity(self):  # {"base_model_dir", "base_revision"}
        raise NotImplementedError

    def check_inference(self):
        raise NotImplementedError

    def prepare(self, row):
        raise NotImplementedError

    def predict(self, prep, use_vision_cache=False):
        raise NotImplementedError

    def load(self, adapter_path, cfg):
        """LoRA を読み込んだハンドルを返す（まだ掛けない）。"""
        raise NotImplementedError

    def apply(self, handle):
        """handle の LoRA を掛ける。None なら全層を元の線形層に戻す。"""
        raise NotImplementedError

    def is_base(self):
        raise NotImplementedError

    def release(self, handle):
        pass


class ExpertRouter:
    """入力ごとに 1 つの専門 LoRA（か元モデル）で答える。推論は 1 本ずつ（基盤は 1 つ）。"""

    def __init__(self, backend, registry, max_resident_bytes=512 << 20, max_resident=3, max_pending=16, prefer=None):
        self.backend = backend
        self.prefer = tuple(prefer or ())
        self.registry = registry
        self.max_resident_bytes = int(max_resident_bytes)
        self.max_resident = int(max_resident)
        self._lock = threading.Lock()
        self._pending = threading.BoundedSemaphore(max(1, int(max_pending)))
        self._loaded = OrderedDict()  # sha256 -> (handle, nbytes)
        self._current = None  # 今掛かっている sha256（None は元モデル）
        self._broken = None
        self._generation = None
        self.stats = {"requests": 0, "by_expert": {}, "fallbacks": 0, "loads": 0, "evictions": 0, "busy": 0}
        snap = registry.snapshot()
        ident = backend.identity()
        for k in ("base_model_dir", "base_revision"):
            if os.path.normpath(str(ident.get(k))) != os.path.normpath(str(snap["base"].get(k))):
                raise AdapterError(f"基盤が登録簿と違います: {k} backend={ident.get(k)!r} registry={snap['base'].get(k)!r}")
        self._base = snap["base"]

    @property
    def resident_bytes(self):
        return sum(n for _, n in self._loaded.values())

    def decide(self, row, task=None):
        return select(row, self.registry.snapshot(), task=task, prefer=self.prefer)

    def predict(self, row, task=None, use_vision_cache=False):
        """(確率, Decision) を返す。同時の要求は max_pending まで待ち、超えたら RouterBusy。"""
        if not self._pending.acquire(blocking=False):
            self.stats["busy"] += 1
            raise RouterBusy("同時要求の上限を超えました")
        try:
            snap = self.registry.snapshot()
            decision = select(row, snap, task=task, prefer=self.prefer)
            with self._lock:
                if self._broken:
                    raise RouterBroken(self._broken)
                self.backend.check_inference()
                self._prune(snap)
                prep = self.backend.prepare(row)
                sha = None
                if decision.expert != BASE:
                    try:
                        self._ensure_loaded(snap["entries"][decision.entry_id])
                        sha = decision.adapter_sha256
                    except AdapterError as e:
                        decision = Decision(BASE, f"load_failed:{decision.expert}:{e}", decision.mode,
                                            requested=decision.requested, features=decision.features)
                        self.stats["fallbacks"] += 1
                self._switch(sha)
                out = self.backend.predict(prep, use_vision_cache=use_vision_cache)
                self.stats["requests"] += 1
                self.stats["by_expert"][decision.expert] = self.stats["by_expert"].get(decision.expert, 0) + 1
                return out, decision
        finally:
            self._pending.release()

    def restore(self):
        """全層を元の線形層に戻し、読み込んだ LoRA を捨てる。"""
        with self._lock:
            self._switch(None)
            for sha in list(self._loaded):
                self._evict(sha)

    def close(self):
        self.restore()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- 内部（lock の中）
    def _switch(self, sha):
        if sha == self._current and (sha is not None or self.backend.is_base()):
            return
        try:
            self._current = "<switching>"
            self.backend.apply(self._loaded[sha][0] if sha is not None else None)
            self._current = sha
        except Exception as e:
            try:
                self.backend.apply(None)
                if not self.backend.is_base():
                    raise RuntimeError("元の線形層に戻りませんでした")
                self._current = None
            except Exception as e2:
                self._broken = f"切り替えに失敗し、元モデルへ戻せませんでした: {e!r} / {e2!r}"
                raise RouterBroken(self._broken) from e
            raise

    def _prune(self, snap):
        if snap["generation"] == self._generation:
            return
        self._generation = snap["generation"]
        active = {snap["entries"][s["active"]]["adapter_sha256"] for s in snap["experts"].values() if s["active"]}
        for sha in list(self._loaded):
            if sha not in active:
                self._evict(sha)

    def _evict(self, sha):
        if sha == self._current:
            self._switch(None)
        handle, _ = self._loaded.pop(sha)
        self.backend.release(handle)
        self.stats["evictions"] += 1

    def _ensure_loaded(self, entry):
        sha = entry["adapter_sha256"]
        if sha in self._loaded:
            self._loaded.move_to_end(sha)
            return
        need = int(entry["tensor_bytes"])
        if need > self.max_resident_bytes:
            raise AdapterError(f"LoRA {need} bytes がメモリ上限 {self.max_resident_bytes} を超えます")
        # 読み込む直前に保管庫の写しを検証し直す
        nbytes = self.registry.verify_entry(entry, self._base)
        apath, cpath = self.registry.entry_paths(entry)
        cfg, _ = load_adapter_config(cpath)
        while self._loaded and (self.resident_bytes + nbytes > self.max_resident_bytes
                                or len(self._loaded) >= self.max_resident):
            self._evict(next(iter(self._loaded)))
        try:
            handle = self.backend.load(apath, cfg)
        except AdapterError:
            raise
        except Exception as e:
            raise AdapterError(f"読み込みに失敗しました: {e!r}") from e
        self._loaded[sha] = (handle, nbytes)
        self.stats["loads"] += 1


class MLXBackend(Backend):
    """H2OStudent（LoRA を足していない素の基盤）を包む。専門ごとの LoRALinear は元の線形層を共有する。"""

    def __init__(self, student):
        import mlx.nn as nn
        from mlx_vlm.trainer.peft import LoRALinear
        from .h2o_student import _get, _set
        if getattr(student, "lora_config", None) is not None:
            raise AdapterError("LoRA を足していない素の H2OStudent を渡してください")
        self._nn, self._LoRALinear, self._set = nn, LoRALinear, _set
        self.student = student
        self.blocks = student.lm.model.layers
        self._base = {}
        for i, block in enumerate(self.blocks):
            for key in ALLOWED_LORA_KEYS:
                lin = _get(block, key)
                if isinstance(lin, LoRALinear):
                    raise AdapterError("基盤に LoRA が既に掛かっています")
                if isinstance(lin, (nn.Linear, nn.QuantizedLinear)):
                    self._base[(i, key)] = lin
        self._patched = set()

    def identity(self):
        return base_identity(self.student.model_dir)

    def check_inference(self):
        if self.student.model.training:
            raise RuntimeError("ExpertRouter は推論専用です（model.training が True）")

    def prepare(self, row):
        return self.student.prepare(row)

    def predict(self, prep, use_vision_cache=False):
        return self.student.predict(prep, use_vision_cache=use_vision_cache)

    def load(self, adapter_path, cfg):
        import mlx.core as mx
        lc = cfg["lora"]
        weights = mx.load(adapter_path)
        modules, used = {}, set()
        for i in lc["layers"]:
            for key in lc["keys"]:
                base = self._base.get((i, key))
                if base is None:
                    continue
                pfx = f"language_model.model.layers.{i}.{key}."
                a, b = weights.get(pfx + "lora_a"), weights.get(pfx + "lora_b")
                if a is None or b is None:
                    raise AdapterError(f"テンソルがありません: {pfx}lora_a/lora_b")
                m = self._LoRALinear.from_base(base, r=lc["rank"], dropout=0.0, scale=lc["scale"])
                if tuple(a.shape) != tuple(m.lora_a.shape) or tuple(b.shape) != tuple(m.lora_b.shape):
                    raise AdapterError(f"形が基盤と合いません: {pfx}")
                m.lora_a, m.lora_b = a, b
                m.eval()
                modules[(i, key)] = m
                used.update((pfx + "lora_a", pfx + "lora_b"))
        if len(modules) != lc["n_modules"] or set(weights) != used:
            raise AdapterError(f"LoRA の層が基盤と合いません: {len(modules)} != {lc['n_modules']}")
        mx.eval([t for m in modules.values() for t in (m.lora_a, m.lora_b)])
        return modules

    def apply(self, handle):
        for (i, key) in list(self._patched):
            self._set(self.blocks[i], key, self._base[(i, key)])
            self._patched.discard((i, key))
        if handle:
            for (i, key), m in handle.items():
                self._patched.add((i, key))
                self._set(self.blocks[i], key, m)

    def is_base(self):
        from .h2o_student import _get
        return all(_get(self.blocks[i], key) is lin for (i, key), lin in self._base.items())
