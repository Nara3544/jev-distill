"""凍結した画像塔の出力をディスク（safetensors）に安全に保存・再利用する LRU キャッシュ。

保存先直下には専用の名前空間ディレクトリ（.jevdistill_vision_cache_v1）とマーカーファイルを作り、
エントリは <root>/<2桁hex>/vfc1_<64桁sha256>.safetensors に限定する。
読み出し・削除・上書きのすべてで、シンボリックリンク非追従（O_NOFOLLOW / lstat）と
safetensors ヘッダの所有者メタデータ（format="vision-disk-v1"）を検査するため、
誤ってモデル重みや run ディレクトリを指定しても無関係なファイルやリンク先には一切触れない。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import struct
import uuid

import mlx.core as mx
from mlx.utils import tree_flatten

_FORMAT_VERSION = "vision-disk-v1"
_NAMESPACE_DIR = ".jevdistill_vision_cache_v1"
_MARKER_FILE = ".cache_namespace.json"
_ENTRY_PREFIX = "vfc1_"
_ENTRY_SUFFIX = ".safetensors"
_TMP_PREFIX = ".tmp.vfc1_"
_TMP_SUFFIX = ".tmp.safetensors"
_KEY_RE = re.compile(r"^[0-9a-f]{64}$")
_SHARD_RE = re.compile(r"^[0-9a-f]{2}$")
_ENTRY_NAME_RE = re.compile(r"^vfc1_([0-9a-f]{64})\.safetensors$")
_MAX_HEADER_BYTES = 1 << 20
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _to_int_nested(obj):
    if isinstance(obj, (list, tuple)):
        return [_to_int_nested(x) for x in obj]
    return int(obj)


def normalize_grid(grid):
    """image_grid_thw を JSON 化できる int の入れ子リストへ正規化する。"""
    if grid is None:
        return None
    if hasattr(grid, "tolist"):
        with mx.stream(mx.cpu):
            grid = grid.tolist()
    return _to_int_nested(grid)


def grid_tuple(grid):
    """メモリキャッシュのキー用ハッシュ可能なタプル表現。"""
    norm = normalize_grid(grid)
    if norm is None:
        return None

    def _tup(x):
        if isinstance(x, list):
            return tuple(_tup(e) for e in x)
        return x

    return _tup(norm)


def array_sha256(arr) -> str:
    """MLX 配列のバイト列を CPU ストリーム上で SHA-256 ハッシュ化する。"""
    with mx.stream(mx.cpu):
        if arr.size == 0:
            return hashlib.sha256(b"").hexdigest()
        flat = mx.contiguous(arr).reshape(-1).view(mx.uint8)
        mx.eval(flat)
        return hashlib.sha256(memoryview(flat)).hexdigest()


def _model_dir_weights_info(model_dir: str | None):
    if not model_dir or not os.path.isdir(model_dir):
        return None
    try:
        from . import h2o_select

        wf = h2o_select.weights_fingerprint(model_dir)
    except (FileNotFoundError, OSError):
        return None
    cfg_path = os.path.join(model_dir, "config.json")
    cfg = None
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = f.read()
    return {"weights": wf, "config": cfg}


def vision_weights_fingerprint(vision_tower, model_dir: str | None = None) -> tuple[str, str, tuple]:
    """画像塔の重みと dtype の指紋を返す: (weights_fp, dtype_str, owners)。

    owners は同じ重みオブジェクトの組かを O(1) の `is` 比較で見分けるためのタプル。
    """
    dtype_str = str(vision_tower.patch_embed.proj.weight.dtype)
    items = []
    if callable(getattr(vision_tower, "parameters", None)):
        flat = tree_flatten(vision_tower.parameters())
        items = sorted(((k, v) for k, v in flat if isinstance(v, mx.array)), key=lambda kv: kv[0])
    if not items:
        items = [("patch_embed.proj.weight", vision_tower.patch_embed.proj.weight)]
        model_info = _model_dir_weights_info(model_dir)
    else:
        model_info = None

    payload = {
        "format": "vision-weights-v1",
        "dtype": dtype_str,
        "fp_tag": getattr(vision_tower, "_fp_tag", None),
        "params": [[name, list(arr.shape), str(arr.dtype), array_sha256(arr)] for name, arr in items],
        "model_info": model_info,
    }
    fp = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    owners = (vision_tower, dtype_str, getattr(vision_tower, "_fp_tag", None), *(arr for _, arr in items))
    return fp, dtype_str, owners


def make_disk_entry_key(
    image_key,
    processor_fp: str,
    limits: tuple[int, int],
    weights_fp: str,
    dtype_str: str,
    grid,
) -> str:
    """ディスクキャッシュ用の厳密なエントリキー（64桁の SHA-256 hex）を作る。"""
    img_key_str = image_key.hex() if isinstance(image_key, (bytes, bytearray)) else str(image_key)
    payload = [
        _FORMAT_VERSION,
        img_key_str,
        processor_fp,
        [int(limits[0]), int(limits[1])],
        weights_fp,
        dtype_str,
        normalize_grid(grid),
    ]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


def validate_entry_key(entry_key: str) -> str:
    if not isinstance(entry_key, str) or not _KEY_RE.fullmatch(entry_key):
        raise ValueError(f"invalid cache entry key: {entry_key!r}")
    return entry_key


def _is_safe_dir(path: str) -> bool:
    try:
        return os.path.lexists(path) and not os.path.islink(path) and stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def _is_safe_reg_file(path: str) -> bool:
    try:
        return os.path.lexists(path) and not os.path.islink(path) and stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def inspect_safetensors_meta(path: str) -> tuple[bool, dict | None]:
    """safetensors のヘッダだけを読み、正当なファイルかどうかと __metadata__ を返す。"""
    fd = None
    try:
        fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < 8:
            return False, None
        raw_len = os.read(fd, 8)
        if len(raw_len) != 8:
            return False, None
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > _MAX_HEADER_BYTES or 8 + header_len > st.st_size:
            return False, None
        chunks = []
        rem = header_len
        while rem > 0:
            part = os.read(fd, rem)
            if not part:
                return False, None
            chunks.append(part)
            rem -= len(part)
        hdr = json.loads(b"".join(chunks).decode("utf-8"))
        if not isinstance(hdr, dict):
            return False, None
        meta = hdr.get("__metadata__")
        if meta is None:
            return True, {}
        if not isinstance(meta, dict):
            return False, None
        return True, meta
    except (OSError, ValueError, UnicodeDecodeError, struct.error):
        return False, None
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def is_owned_safetensors_meta(meta: dict | None, entry_key: str | None = None) -> bool:
    """ディスクキャッシュ自身が書いた safetensors ヘッダかどうかを確かめる。"""
    if not isinstance(meta, dict) or meta.get("format") != _FORMAT_VERSION:
        return False
    if entry_key is not None and meta.get("entry_key") != entry_key:
        return False
    return True


class DiskFeatureCache:
    """容量上限と整合性検証つきのディスク特徴キャッシュ（専用名前空間内で safetensors 保存）。"""

    def __init__(self, cache_dir: str | os.PathLike[str] | None, max_bytes: int = 1024 << 20, max_count: int = 2048):
        if max_bytes < 0 or max_count < 0:
            raise ValueError("negative disk cache limit")
        self.cache_dir = os.fspath(cache_dir) if cache_dir else None
        self.root_dir = os.path.join(self.cache_dir, _NAMESPACE_DIR) if self.cache_dir else None
        self.max_bytes = int(max_bytes)
        self.max_count = int(max_count)
        self.hits = 0
        self.misses = 0
        self.corrupt = 0
        self.evictions = 0
        self.oversize = 0
        self.writes = 0

    @property
    def enabled(self) -> bool:
        return bool(self.cache_dir) and self.max_bytes > 0 and self.max_count > 0

    def entry_path(self, entry_key: str) -> str:
        if not self.root_dir:
            raise ValueError("disk cache directory is not configured")
        key = validate_entry_key(entry_key)
        return os.path.join(self.root_dir, key[:2], f"{_ENTRY_PREFIX}{key}{_ENTRY_SUFFIX}")

    def _path_for(self, entry_key: str) -> str:
        return self.entry_path(entry_key)

    def _path_within_namespace(self, path: str) -> bool:
        if not self.root_dir or not _is_safe_dir(self.root_dir):
            return False
        real_root = os.path.realpath(self.root_dir)
        real_path = os.path.realpath(path)
        try:
            common = os.path.commonpath([real_root, real_path])
        except ValueError:
            return False
        return common == real_root and real_path != real_root

    def _has_valid_marker(self) -> bool:
        if not self.root_dir:
            return False
        marker = os.path.join(self.root_dir, _MARKER_FILE)
        if not _is_safe_reg_file(marker) or not self._path_within_namespace(marker):
            return False
        fd = None
        try:
            fd = os.open(marker, os.O_RDONLY | _O_NOFOLLOW)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size > 4096:
                return False
            data = json.loads(os.read(fd, 4096).decode("utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            return False
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        return isinstance(data, dict) and data.get("format") == _FORMAT_VERSION and data.get("namespace") == _NAMESPACE_DIR

    def _is_valid_namespace(self) -> bool:
        if not self.enabled or not self.cache_dir or not self.root_dir:
            return False
        if not _is_safe_dir(self.cache_dir) or not _is_safe_dir(self.root_dir):
            return False
        real_base = os.path.realpath(self.cache_dir)
        real_root = os.path.realpath(self.root_dir)
        if os.path.dirname(real_root) != real_base or os.path.basename(real_root) != _NAMESPACE_DIR:
            return False
        return self._has_valid_marker()

    def _ensure_namespace(self) -> bool:
        if not self.enabled or not self.cache_dir or not self.root_dir:
            return False
        if os.path.lexists(self.cache_dir):
            if not _is_safe_dir(self.cache_dir):
                return False
        else:
            try:
                os.makedirs(self.cache_dir, exist_ok=True)
            except OSError:
                return False
            if not _is_safe_dir(self.cache_dir):
                return False

        real_base = os.path.realpath(self.cache_dir)
        if os.path.lexists(self.root_dir):
            if not _is_safe_dir(self.root_dir):
                return False
            real_root = os.path.realpath(self.root_dir)
            if os.path.dirname(real_root) != real_base or os.path.basename(real_root) != _NAMESPACE_DIR:
                return False
            if self._has_valid_marker():
                return True
            try:
                existing = os.listdir(self.root_dir)
            except OSError:
                return False
            if existing:
                return False
        else:
            try:
                os.mkdir(self.root_dir)
            except FileExistsError:
                pass
            except OSError:
                return False
            if not _is_safe_dir(self.root_dir):
                return False
            real_root = os.path.realpath(self.root_dir)
            if os.path.dirname(real_root) != real_base or os.path.basename(real_root) != _NAMESPACE_DIR:
                return False

        marker = os.path.join(self.root_dir, _MARKER_FILE)
        tmp_marker = os.path.join(self.root_dir, f".tmp.{_MARKER_FILE}.{os.getpid()}.{uuid.uuid4().hex}")
        payload = json.dumps({"format": _FORMAT_VERSION, "namespace": _NAMESPACE_DIR}, ensure_ascii=False)
        try:
            fd = os.open(tmp_marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, 0o644)
            try:
                os.write(fd, payload.encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
            if os.path.lexists(marker):
                try:
                    os.unlink(tmp_marker)
                except OSError:
                    pass
                return self._is_valid_namespace()
            os.replace(tmp_marker, marker)
        except OSError:
            try:
                if os.path.exists(tmp_marker):
                    os.unlink(tmp_marker)
            except OSError:
                pass
            return False
        return self._is_valid_namespace()

    def _scan_entries(self) -> list[tuple[int, str, int]]:
        if not self._is_valid_namespace() or not self.root_dir:
            return []
        out: list[tuple[int, str, int]] = []
        try:
            with os.scandir(self.root_dir) as shard_it:
                shards = list(shard_it)
        except OSError:
            return []
        for shard in shards:
            if not _SHARD_RE.fullmatch(shard.name):
                continue
            try:
                if shard.is_symlink() or not shard.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            if not self._path_within_namespace(shard.path):
                continue
            try:
                with os.scandir(shard.path) as entry_it:
                    items = list(entry_it)
            except OSError:
                continue
            for item in items:
                m = _ENTRY_NAME_RE.fullmatch(item.name)
                if not m or m.group(1)[:2] != shard.name:
                    continue
                try:
                    if item.is_symlink() or not item.is_file(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                if not self._path_within_namespace(item.path):
                    continue
                is_valid, meta = inspect_safetensors_meta(item.path)
                if not is_valid or not is_owned_safetensors_meta(meta, entry_key=m.group(1)):
                    continue
                try:
                    st = os.lstat(item.path)
                except OSError:
                    continue
                out.append((st.st_mtime_ns, item.path, st.st_size))
        out.sort(key=lambda entry: (entry[0], entry[1]))
        return out

    def _evict_for(self, protect_path: str | None = None, reserve_bytes: int = 0, reserve_count: int = 0) -> None:
        if not self._is_valid_namespace():
            return
        protect_real = os.path.realpath(protect_path) if protect_path else None
        entries = self._scan_entries()
        others = [e for e in entries if os.path.realpath(e[1]) != protect_real]
        total_bytes = sum(sz for _, _, sz in others) + reserve_bytes
        total_count = len(others) + reserve_count
        if protect_path is not None and reserve_count == 0 and _is_safe_reg_file(protect_path) and self._path_within_namespace(protect_path):
            try:
                total_bytes += os.lstat(protect_path).st_size
                total_count += 1
            except OSError:
                pass
        for _mtime, path, size in others:
            if total_bytes <= self.max_bytes and total_count <= self.max_count:
                break
            if not _is_safe_reg_file(path) or not self._path_within_namespace(path):
                continue
            m = _ENTRY_NAME_RE.fullmatch(os.path.basename(path))
            is_valid, meta = inspect_safetensors_meta(path)
            if not m or not is_valid or not is_owned_safetensors_meta(meta, entry_key=m.group(1)):
                continue
            try:
                os.unlink(path)
                total_bytes -= size
                total_count -= 1
                self.evictions += 1
            except OSError:
                continue

    def _safe_unlink_corrupt(self, path: str) -> None:
        if not _is_safe_reg_file(path) or not self._path_within_namespace(path):
            return
        m = _ENTRY_NAME_RE.fullmatch(os.path.basename(path))
        if not m:
            return
        is_valid, meta = inspect_safetensors_meta(path)
        if is_valid and not is_owned_safetensors_meta(meta):
            return
        try:
            os.unlink(path)
        except OSError:
            pass

    def get(self, entry_key: str, expected_dtype: str, expected_grid=None):
        if not self.enabled or not entry_key:
            return None
        try:
            key = validate_entry_key(entry_key)
            path = self.entry_path(key)
        except ValueError:
            self.misses += 1
            return None
        if not self._is_valid_namespace():
            self.misses += 1
            return None
        shard_dir = os.path.dirname(path)
        if not _is_safe_dir(shard_dir) or not self._path_within_namespace(shard_dir):
            self.misses += 1
            return None
        if not os.path.lexists(path):
            self.misses += 1
            return None
        if not _is_safe_reg_file(path) or not self._path_within_namespace(path):
            self.misses += 1
            return None
        is_valid, hdr_meta = inspect_safetensors_meta(path)
        if is_valid and not is_owned_safetensors_meta(hdr_meta):
            self.misses += 1
            return None
        try:
            with mx.stream(mx.cpu):
                loaded, meta = mx.load(path, return_metadata=True)
            if not isinstance(loaded, dict) or "feats" not in loaded or not isinstance(meta, dict):
                raise ValueError("missing feats or metadata")
            if not is_owned_safetensors_meta(meta, entry_key=key):
                raise ValueError("ownership metadata mismatch")
            if meta.get("dtype") != expected_dtype:
                raise ValueError("metadata dtype mismatch")
            arr = loaded["feats"]
            if str(arr.dtype) != expected_dtype:
                raise ValueError("tensor dtype mismatch")
            if meta.get("shape") != json.dumps(list(arr.shape)):
                raise ValueError("shape mismatch")
            if expected_grid is not None:
                if meta.get("grid") != json.dumps(normalize_grid(expected_grid)):
                    raise ValueError("grid mismatch")
            if array_sha256(arr) != meta.get("sha256"):
                raise ValueError("sha256 mismatch")
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            self.corrupt += 1
            self.misses += 1
            self._safe_unlink_corrupt(path)
            return None
        try:
            if os.utime in os.supports_follow_symlinks:
                os.utime(path, None, follow_symlinks=False)
            elif _is_safe_reg_file(path) and self._path_within_namespace(path):
                os.utime(path, None)
        except OSError:
            pass
        self.hits += 1
        return arr

    def put(self, entry_key: str, feats, grid=None) -> bool:
        if not self.enabled or not entry_key:
            return False
        try:
            key = validate_entry_key(entry_key)
        except ValueError:
            return False
        mx.eval(feats)
        if int(feats.nbytes) > self.max_bytes:
            self.oversize += 1
            return False
        if not self._ensure_namespace():
            return False
        path = self.entry_path(key)
        shard_dir = os.path.dirname(path)
        if os.path.lexists(shard_dir):
            if not _is_safe_dir(shard_dir) or not self._path_within_namespace(shard_dir):
                return False
        else:
            try:
                os.mkdir(shard_dir)
            except FileExistsError:
                pass
            except OSError:
                return False
            if not _is_safe_dir(shard_dir) or not self._path_within_namespace(shard_dir):
                return False
        if os.path.lexists(path):
            if not _is_safe_reg_file(path) or not self._path_within_namespace(path):
                return False
            is_valid, existing_meta = inspect_safetensors_meta(path)
            if is_valid and not is_owned_safetensors_meta(existing_meta):
                return False

        meta = {
            "format": _FORMAT_VERSION,
            "entry_key": key,
            "dtype": str(feats.dtype),
            "shape": json.dumps(list(feats.shape)),
            "grid": json.dumps(normalize_grid(grid)),
            "sha256": array_sha256(feats),
        }
        tmp_path = os.path.join(shard_dir, f"{_TMP_PREFIX}{key}.{os.getpid()}.{uuid.uuid4().hex}{_TMP_SUFFIX}")
        try:
            with mx.stream(mx.cpu):
                mx.save_safetensors(tmp_path, {"feats": feats}, metadata=meta)
            file_size = os.lstat(tmp_path).st_size
            if file_size > self.max_bytes:
                self.oversize += 1
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                return False
            self._evict_for(protect_path=path, reserve_bytes=file_size, reserve_count=1)
            with open(tmp_path, "r+b") as f:
                os.fsync(f.fileno())
            if os.path.lexists(path):
                if not _is_safe_reg_file(path) or not self._path_within_namespace(path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    return False
            os.replace(tmp_path, path)
            self.writes += 1
        except BaseException:
            try:
                if os.path.lexists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
            raise
        self._evict_for(protect_path=path)
        return True

    def stats(self) -> dict:
        entries = self._scan_entries()
        return {
            "hits": self.hits,
            "misses": self.misses,
            "corrupt": self.corrupt,
            "evictions": self.evictions,
            "oversize": self.oversize,
            "writes": self.writes,
            "count": len(entries),
            "bytes": sum(sz for _, _, sz in entries),
            "max_count": self.max_count,
            "max_bytes": self.max_bytes,
            "dir": self.cache_dir,
            "root_dir": self.root_dir,
        }
