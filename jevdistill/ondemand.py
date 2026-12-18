"""単一プロセス・オンデマンド推論ランタイム（施策 1）。

H2OStudent と expert_router を土台に、常駐不要で「必要時起動・連続高速・不要時解放」を実現する。
主な要素:
  - 遅延ロード（初回推論まで重みを読まない）と将来のモデル生成関数（student_factory）の注入
  - 文章・ローカル画像の定型確率（one-way、row の options 順、H2OPrompt + label_rows fp32）
  - 連続要求の再利用:
      1) label_rows キャッシュ（cache_labels=True）
      2) 画像特徴の件数・バイト上限付き LRU（H2OStudent._vision_cache）
      3) マルチモーダル + テキスト共通 LM 接頭辞キャッシュ（KVCache + ArraysCache スナップショット、上限付き LRU）
      4) 接頭辞を再利用しない単発要求での cache=None 経路（make_cache 確保を省略）
  - MLX 再利用キャッシュ上限の既定 1 GiB（mx.set_cache_limit(1 << 30)）
  - アイドル自動解放（idle_unload_s）・明示解放（unload）・終了（close）・スレッド競合保護（Lock + max_pending）

このモジュール自体は mlx をトップレベルで import せず（遅延 import）、CPU モックでの単体試験に対応する。
"""
from __future__ import annotations

import copy
import gc
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Callable

from . import expert_router as er
from .feature_cache import image_key
from .h2o_prompt import DEFAULT_MODEL, row_to_question, unpermute

DEFAULT_MLX_CACHE_LIMIT_BYTES = 1 << 30  # 1 GiB
DEFAULT_VISION_CACHE_COUNT = 256
DEFAULT_VISION_CACHE_BYTES = 256 << 20  # 256 MiB
DEFAULT_PREFIX_CACHE_ENTRIES = 0
DEFAULT_PREFIX_CACHE_BYTES = 256 << 20  # 256 MiB
DEFAULT_PREFIX_MIN_TOKENS = 256
DEFAULT_PREFILL_CHUNK = 4096
DEFAULT_IDLE_UNLOAD_S = 90.0
DEFAULT_MAX_PENDING = 16
DEFAULT_MAX_RESIDENT_BYTES = 512 << 20
DEFAULT_MAX_RESIDENT = 3
DEFAULT_MAX_MODEL_LEN = 40960
DEFAULT_MAX_IMAGES = 4

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


class OnDemandError(Exception):
    """オンデマンド推論ランタイムの基底例外。"""


class OnDemandInputError(OnDemandError):
    """入力行・ローカル画像パス・プロンプト長の不正。"""


class OnDemandBusy(OnDemandError):
    """同時実行待ち数の上限（max_pending）を超えた。"""


class OnDemandClosed(OnDemandError):
    """既に close() 済みのエンジンに対する推論要求。"""


class OnDemandConflictError(OnDemandError):
    """学習プロセスとの競合など、安全上の実行拒否。"""


@dataclass
class OnDemandConfig:
    model_dir: str = DEFAULT_MODEL
    state_dir: str | None = None
    adapter_dir: str | None = None
    prefer: tuple[str, ...] = ()
    max_resident_bytes: int = DEFAULT_MAX_RESIDENT_BYTES
    max_resident: int = DEFAULT_MAX_RESIDENT
    max_pending: int = DEFAULT_MAX_PENDING
    mlx_cache_limit_bytes: int | None = DEFAULT_MLX_CACHE_LIMIT_BYTES
    vision_cache_count: int = DEFAULT_VISION_CACHE_COUNT
    vision_cache_bytes: int = DEFAULT_VISION_CACHE_BYTES
    prefix_cache_entries: int = DEFAULT_PREFIX_CACHE_ENTRIES
    prefix_cache_bytes: int = DEFAULT_PREFIX_CACHE_BYTES
    prefix_min_tokens: int = DEFAULT_PREFIX_MIN_TOKENS
    prefill_chunk: int = DEFAULT_PREFILL_CHUNK
    max_model_len: int = DEFAULT_MAX_MODEL_LEN
    max_images: int = DEFAULT_MAX_IMAGES
    cache_labels: bool = True
    single_shot_no_cache: bool = True
    idle_unload_s: float | None = DEFAULT_IDLE_UNLOAD_S
    adaptive_resolution: bool = True

    def __post_init__(self) -> None:
        self.prefer = tuple(self.prefer or ())
        if self.max_resident_bytes < 0 or self.max_resident < 1:
            raise ValueError("max_resident_bytes >= 0 and max_resident >= 1 required")
        if self.max_pending < 1:
            raise ValueError("max_pending must be >= 1")
        if self.mlx_cache_limit_bytes is not None and self.mlx_cache_limit_bytes < 0:
            raise ValueError("mlx_cache_limit_bytes must be >= 0")
        if self.vision_cache_count < 0 or self.vision_cache_bytes < 0:
            raise ValueError("vision cache limits must be >= 0")
        if self.prefix_cache_entries < 0 or self.prefix_cache_bytes < 0 or self.prefix_min_tokens < 0:
            raise ValueError("prefix cache limits must be >= 0")
        if self.prefill_chunk < 1 or self.max_model_len < 1 or self.max_images < 0:
            raise ValueError("prefill_chunk, max_model_len >= 1 and max_images >= 0 required")
        if self.idle_unload_s is not None and self.idle_unload_s < 0:
            raise ValueError("idle_unload_s must be >= 0 or None")


def _grid_tuple(grid: Any) -> tuple[Any, ...]:
    if grid is None:
        return ()
    if hasattr(grid, "tolist"):
        grid = grid.tolist()
    if isinstance(grid, (list, tuple)):
        return tuple(_grid_tuple(x) for x in grid)
    return (int(grid),)


def _array_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    mx_mod = sys.modules.get("mlx.core")
    if mx_mod is not None and isinstance(a, mx_mod.array) and isinstance(b, mx_mod.array):
        return bool(mx_mod.array_equal(a, b).item())
    if hasattr(a, "tolist") and hasattr(b, "tolist"):
        return a.tolist() == b.tolist()
    return a == b


def _eval_arrays(items: list[Any]) -> None:
    if not items:
        return
    mx_mod = sys.modules.get("mlx.core")
    if mx_mod is None:
        return
    arrs = [x for x in items if isinstance(x, mx_mod.array)]
    if arrs:
        mx_mod.eval(arrs)


def _copy_state_value(val: Any) -> Any:
    if val is None:
        return None
    mx_mod = sys.modules.get("mlx.core")
    if mx_mod is not None and isinstance(val, mx_mod.array):
        return val + 0 if val.dtype != mx_mod.bool_ else mx_mod.array(val)
    if hasattr(val, "copy"):
        return val.copy()
    return copy.deepcopy(val)


def _value_nbytes(val: Any) -> int:
    if val is None:
        return 0
    nb = getattr(val, "nbytes", None)
    if isinstance(nb, int):
        return nb
    if isinstance(val, (list, tuple)):
        return sum(_value_nbytes(x) for x in val)
    return sys.getsizeof(val)


def _save_cache_state(cache: list[Any]) -> tuple[list[list[Any]], int]:
    saved: list[list[Any]] = []
    flat: list[Any] = []
    nbytes = 0
    for layer_cache in cache:
        if layer_cache is None:
            saved.append([])
            continue
        st = getattr(layer_cache, "state", None)
        if st is None:
            saved.append([])
            continue
        copied = [_copy_state_value(x) for x in st]
        saved.append(copied)
        for x in copied:
            if x is not None:
                flat.append(x)
                nbytes += _value_nbytes(x)
    _eval_arrays(flat)
    return saved, nbytes


def _restore_cache(lm: Any, saved: list[list[Any]]) -> list[Any]:
    cache = lm.make_cache()
    for layer_cache, st in zip(cache, saved):
        if layer_cache is None:
            continue
        layer_cache.state = [_copy_state_value(x) for x in st]
    return cache


def resolve_local_image(path: str, base_dir: str | None = None) -> str:
    """ローカル画像パスのみ許可し、存在を確認して絶対パスを返す。通信 URL 等は拒否する。"""
    if not isinstance(path, str) or not path.strip():
        raise OnDemandInputError(f"画像パスが不正です: {path!r}")
    p = path.strip()
    if _URL_SCHEME_RE.match(p) or p.lower().startswith("data:"):
        raise OnDemandInputError(f"外部 URL / data URI は利用できません（ローカル画像パスのみ）: {p!r}")
    expanded = os.path.expanduser(p)
    if os.path.isabs(expanded):
        candidate = os.path.normpath(expanded)
    else:
        candidates = []
        if base_dir:
            candidates.append(os.path.normpath(os.path.join(os.path.abspath(base_dir), expanded)))
        candidates.append(os.path.normpath(os.path.abspath(expanded)))
        candidates.append(os.path.normpath(os.path.join(_ROOT, expanded)))
        candidate = next((c for c in candidates if os.path.isfile(c)), candidates[0])
    if not os.path.isfile(candidate):
        raise OnDemandInputError(f"ローカル画像ファイルが見つかりません: {path!r}")
    return candidate


def validate_row(row: Any, *, max_images: int = DEFAULT_MAX_IMAGES, base_dir: str | None = None) -> dict:
    """入力行の構造とローカル画像パスを検証し、正規化した写しを返す。"""
    if not isinstance(row, dict):
        raise OnDemandInputError("入力行は JSON オブジェクトである必要があります")
    out = dict(row)
    if "q" in out:
        q = out["q"]
        if not isinstance(q, dict) or not q.get("type"):
            raise OnDemandInputError("q は type を持つオブジェクトである必要があります")
    else:
        try:
            row_to_question(out)
        except Exception as exc:
            raise OnDemandInputError(f"問いの形式が不正です: {exc}") from exc

    images = out.get("images")
    if images is not None:
        if not isinstance(images, (list, tuple)):
            raise OnDemandInputError("images はリストである必要があります")
        if len(images) > max_images:
            raise OnDemandInputError(f"画像枚数が上限を超えています: {len(images)} > {max_images}")
        if images:
            out["images"] = [resolve_local_image(p, base_dir=base_dir) for p in images]
        else:
            out["images"] = []
    return out


def split_request_envelope(req: Any, default_task: str | None = None) -> tuple[dict, str | None, dict[str, Any]]:
    """素の row または {"row": ..., "task": ..., ...} の包みを分解する。"""
    if not isinstance(req, dict):
        raise OnDemandInputError("要求は JSON オブジェクトである必要があります")
    if "row" in req:
        extra = set(req) - {"row", "task", "reuse_prefix", "use_vision_cache", "id"}
        if extra:
            raise OnDemandInputError(f"不明な要求フィールドがあります: {sorted(extra)}")
        row = req["row"]
        if not isinstance(row, dict):
            raise OnDemandInputError("row は JSON オブジェクトである必要があります")
        if "id" in req and "id" not in row:
            row = dict(row, id=req["id"])
        task = default_task if default_task is not None else req.get("task")
        opts = {
            "reuse_prefix": bool(req.get("reuse_prefix", True)),
            "use_vision_cache": bool(req.get("use_vision_cache", True)),
        }
        return row, task, opts
    return req, default_task, {"reuse_prefix": True, "use_vision_cache": True}


@dataclass
class _PrefixEntry:
    scope: tuple[Any, ...]
    prefix_ids: tuple[int, ...]
    pos_prefix: Any
    saved_state: list[list[Any]]
    nbytes: int


class PrefixCache:
    """LM 接頭辞状態（KVCache + ArraysCache）の件数・バイト上限付き LRU。"""

    def __init__(self, max_entries: int = DEFAULT_PREFIX_CACHE_ENTRIES, max_bytes: int = DEFAULT_PREFIX_CACHE_BYTES):
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("negative prefix cache limit")
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self._entries: OrderedDict[tuple[tuple[Any, ...], tuple[int, ...]], _PrefixEntry] = OrderedDict()
        self.size = 0
        self.peak = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.oversize = 0

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0 and self.max_bytes > 0

    def match(self, scope: tuple[Any, ...], ids: list[int] | tuple[int, ...], pos: Any = None) -> _PrefixEntry | None:
        if not self.enabled:
            return None
        n = len(ids)
        best_key = None
        best_entry = None
        best_len = 0
        for key, entry in self._entries.items():
            if entry.scope != scope:
                continue
            plen = len(entry.prefix_ids)
            if plen >= n or plen <= best_len:
                continue
            if tuple(ids[:plen]) != entry.prefix_ids:
                continue
            if pos is not None and entry.pos_prefix is not None:
                if not _array_equal(pos[..., :plen], entry.pos_prefix):
                    continue
            best_key = key
            best_entry = entry
            best_len = plen
        if best_entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(best_key)
        self.hits += 1
        return best_entry

    def put(
        self,
        scope: tuple[Any, ...],
        prefix_ids: tuple[int, ...],
        pos_prefix: Any,
        saved_state: list[list[Any]],
        nbytes: int,
    ) -> bool:
        if not self.enabled or not prefix_ids:
            return False
        if nbytes > self.max_bytes:
            self.oversize += 1
            return False
        key = (scope, prefix_ids)
        if key in self._entries:
            old = self._entries.pop(key)
            self.size -= old.nbytes
        while self._entries and (len(self._entries) >= self.max_entries or self.size + nbytes > self.max_bytes):
            _, evicted = self._entries.popitem(last=False)
            self.size -= evicted.nbytes
            self.evictions += 1
        if len(self._entries) >= self.max_entries:
            return False
        self._entries[key] = _PrefixEntry(
            scope=scope,
            prefix_ids=prefix_ids,
            pos_prefix=pos_prefix,
            saved_state=saved_state,
            nbytes=nbytes,
        )
        self.size += nbytes
        self.peak = max(self.peak, self.size)
        return True

    def clear(self) -> None:
        self._entries.clear()
        self.size = 0

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "oversize": self.oversize,
            "bytes": self.size,
            "peak_bytes": self.peak,
            "count": len(self._entries),
            "max_entries": self.max_entries,
            "max_bytes": self.max_bytes,
        }


def _common_prefix_len(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...], max_len: int) -> int:
    limit = min(len(a), len(b), max_len)
    for i in range(limit):
        if a[i] != b[i]:
            return i
    return limit


def _find_last_subseq(seq: list[int], sub: list[int]) -> int | None:
    if not sub or len(sub) > len(seq):
        return None
    m = len(sub)
    for i in range(len(seq) - m, -1, -1):
        if seq[i : i + m] == sub:
            return i
    return None


def _compute_prefix_split_hint(student: Any, row: dict, prep: dict) -> int | None:
    """H2O の prompt 構造（record: ... の直後、\\nquestion: の直前）から初回スナップショット位置を推定する。"""
    explicit = prep.get("_prefix_split_hint")
    if explicit is not None:
        return int(explicit)
    prompt = getattr(student, "prompt", None)
    encode = getattr(student, "encode", None)
    ids = prep.get("ids")
    if prompt is None or not callable(encode) or not ids:
        return None
    try:
        if "q" in row:
            q = row["q"]
        else:
            q, _ = row_to_question(row)
        images = row.get("images") or []
        state = row.get("state", "")
        if images:
            text, _, _ = prompt.image_prompt(state, q, len(images))
            vis_slot = getattr(prompt, "vision_slot", "<|vision_start|><|image_pad|><|vision_end|>")
            vis_end_tag = "<|vision_end|>"
            vis_end_str = text.rfind(vis_end_tag)
            if vis_end_str == -1:
                return None
            q_idx = text.find("\nquestion:", vis_end_str)
            if q_idx == -1:
                return None
            slot_ids = encode(vis_slot)
            if not slot_ids:
                return None
            vis_end_id = slot_ids[-1]
            # ids の最後の <|vision_end|> の直後までがシステム + 全画像トークン
            vis_end_pos = None
            for i in range(len(ids) - 1, -1, -1):
                if ids[i] == vis_end_id:
                    vis_end_pos = i
                    break
            if vis_end_pos is None:
                return None
            after_vis = vis_end_pos + 1
            rec_text = text[vis_end_str + len(vis_end_tag) : q_idx]
            rec_ids = encode(rec_text)
            k = _common_prefix_len(rec_ids, ids[after_vis:], max(0, len(ids) - 1 - after_vis))
            return after_vis + k
        text, _, _ = prompt.text_prompt(state, q)
        q_idx = text.find("\nquestion:")
        if q_idx == -1:
            return None
        head_ids = encode(text[:q_idx])
        return _common_prefix_len(head_ids, ids, max(0, len(ids) - 1))
    except Exception:
        return None


class _OnDemandBackend(er.Backend):
    """ExpertRouter の Backend を包み、LoRA 切り替え時の接頭辞キー更新と高速推論経路を接続する。"""

    def __init__(self, inner: er.Backend, engine: OnDemandEngine):
        self.inner = inner
        self.engine = engine
        self._load_seq = 0
        self._handle_keys: dict[int, tuple[str, int]] = {}
        self.active_adapter_key: Any = ("base",)

    def identity(self):
        return self.inner.identity()

    def check_inference(self):
        return self.inner.check_inference()

    def prepare(self, row):
        prep = self.inner.prepare(row)
        if isinstance(prep, dict) and "_prefix_split_hint" not in prep:
            hint = _compute_prefix_split_hint(self.engine._student, row, prep)
            if hint is not None:
                prep["_prefix_split_hint"] = hint
        return prep

    def load(self, adapter_path, cfg):
        handle = self.inner.load(adapter_path, cfg)
        self._load_seq += 1
        tag = handle.get("sha") if isinstance(handle, dict) and "sha" in handle else os.path.basename(os.path.dirname(adapter_path))
        self._handle_keys[id(handle)] = (str(tag), self._load_seq)
        return handle

    def apply(self, handle):
        self.inner.apply(handle)
        if handle is None:
            self.active_adapter_key = ("base",)
        else:
            key = self._handle_keys.get(id(handle))
            if key is None:
                self._load_seq += 1
                key = (f"handle:{id(handle)}", self._load_seq)
                self._handle_keys[id(handle)] = key
            self.active_adapter_key = ("lora", key)

    def is_base(self):
        return self.inner.is_base()

    def release(self, handle):
        self._handle_keys.pop(id(handle), None)
        self.inner.release(handle)

    def predict(self, prep, use_vision_cache=False):
        return self.engine._predict_for_router(prep, adapter_key=self.active_adapter_key, use_vision_cache=use_vision_cache)


class OnDemandEngine:
    """単一プロセスのオンデマンド推論エンジン。

    - 初回推論までモデルを生成・ロードしない（lazy load）。
    - `student_factory` / `backend_factory` を注入可能。
    - `state_dir` または `registry` 指定時は `ExpertRouter` で専門 LoRA を安全に切り替える。
    - 連続要求向けに `label_rows` キャッシュ、画像特徴 LRU、LM 接頭辞キャッシュを統合する。
    - 接頭辞を再利用しない単発要求では `cache=None` で実行し不要なキャッシュ確保を省く。
    - `idle_unload_s` 経過後に重みとキャッシュを自動解放し、次要求で再ロードする。
    - `close()` で安全に停止・解放し、以後の推論を拒否する。
    """

    def __init__(
        self,
        config: OnDemandConfig | None = None,
        *,
        registry: er.Registry | None = None,
        student_factory: Callable[[], Any] | None = None,
        backend_factory: Callable[[Any], er.Backend] | None = None,
        mlx_set_cache_limit_fn: Callable[[int], Any] | None = None,
        mlx_clear_cache_fn: Callable[[], Any] | None = None,
        conflict_check_fn: Callable[[], None] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ):
        self.config = config or OnDemandConfig()
        if registry is not None:
            self.registry = registry
        elif self.config.state_dir:
            self.registry = er.Registry(self.config.state_dir)
        else:
            self.registry = None

        self._student_factory = student_factory
        self._backend_factory = backend_factory
        self._mlx_set_cache_limit_fn = mlx_set_cache_limit_fn
        self._mlx_clear_cache_fn = mlx_clear_cache_fn
        self._conflict_check_fn = conflict_check_fn
        self._clock = clock_fn or time.monotonic

        self._lock = threading.RLock()
        self._pending = threading.BoundedSemaphore(self.config.max_pending)
        self._student: Any = None
        self._backend: _OnDemandBackend | None = None
        self._router: er.ExpertRouter | None = None
        self._closed = False
        self._last_used = 0.0
        self._idle_timer: threading.Timer | None = None

        self._prefix_cache = PrefixCache(self.config.prefix_cache_entries, self.config.prefix_cache_bytes)
        self._last_ids: OrderedDict[tuple[Any, ...], tuple[int, ...]] = OrderedDict()
        self._last_step_meta: dict[str, Any] = {}
        self._current_reuse_prefix = True
        self._mlx_cache_limit_applied: int | None = None

        self._stats: dict[str, Any] = {
            "loads": 0,
            "unloads": 0,
            "idle_unloads": 0,
            "requests": 0,
            "busy": 0,
            "errors": 0,
            "single_shot_no_cache_calls": 0,
        }

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._student is not None

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def vision_cache_enabled(self) -> bool:
        return self.config.vision_cache_count > 0 and self.config.vision_cache_bytes > 0

    def _apply_mlx_cache_limit(self) -> None:
        limit = self.config.mlx_cache_limit_bytes
        if limit is None:
            return
        if self._mlx_set_cache_limit_fn is not None:
            self._mlx_set_cache_limit_fn(limit)
            self._mlx_cache_limit_applied = limit
            return
        try:
            import mlx.core as mx

            mx.set_cache_limit(limit)
            self._mlx_cache_limit_applied = limit
        except ImportError:
            pass

    def _clear_mlx_cache(self) -> None:
        if self._mlx_clear_cache_fn is not None:
            self._mlx_clear_cache_fn()
            return
        mx_mod = sys.modules.get("mlx.core")
        if mx_mod is not None:
            mx_mod.clear_cache()

    def _build_default_student(self) -> Any:
        from .h2o_student import H2OStudent

        return H2OStudent(self.config.model_dir)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise OnDemandClosed("OnDemandEngine は既に終了しています")
        if self._student is not None:
            return
        if self._conflict_check_fn is not None:
            self._conflict_check_fn()
        self._apply_mlx_cache_limit()
        student = self._student_factory() if self._student_factory is not None else self._build_default_student()
        try:
            if self.registry is None and self.config.adapter_dir and getattr(student, "lora_config", None) is None:
                student.load_adapters(self.config.adapter_dir)
            if hasattr(student, "cache_labels"):
                student.cache_labels = bool(self.config.cache_labels)
            if hasattr(student, "configure_cache"):
                student.configure_cache(self.config.vision_cache_count, self.config.vision_cache_bytes)
            model = getattr(student, "model", None)
            if model is not None and hasattr(model, "eval"):
                model.eval()
            backend = None
            router = None
            if self.registry is not None:
                inner = self._backend_factory(student) if self._backend_factory is not None else er.MLXBackend(student)
                backend = _OnDemandBackend(inner, self)
                router = er.ExpertRouter(
                    backend,
                    self.registry,
                    max_resident_bytes=self.config.max_resident_bytes,
                    max_resident=self.config.max_resident,
                    max_pending=self.config.max_pending,
                    prefer=self.config.prefer,
                )
        except Exception:
            self._student = self._backend = self._router = None
            gc.collect()
            self._clear_mlx_cache()
            raise
        self._student = student
        self._backend = backend
        self._router = router
        self._stats["loads"] += 1
        self._last_used = self._clock()
        self._arm_idle_timer_locked()

    def _cancel_idle_timer_locked(self) -> None:
        timer = self._idle_timer
        self._idle_timer = None
        if timer is not None:
            timer.cancel()

    def _arm_idle_timer_locked(self, delay_s: float | None = None) -> None:
        idle_s = self.config.idle_unload_s
        if not idle_s or idle_s <= 0 or self._closed or self._student is None:
            return
        if self._idle_timer is not None:
            return
        wait_s = idle_s if delay_s is None else max(0.001, float(delay_s))
        timer = threading.Timer(wait_s, self._idle_timer_cb)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _idle_timer_cb(self) -> None:
        with self._lock:
            self._idle_timer = None
            if self._closed or self._student is None:
                return
            idle_s = self.config.idle_unload_s
            if not idle_s or idle_s <= 0:
                return
            elapsed = self._clock() - self._last_used
            if elapsed >= idle_s:
                self._unload_locked(is_idle=True)
            else:
                self._arm_idle_timer_locked(idle_s - elapsed)

    def _unload_locked(self, *, is_idle: bool = False) -> bool:
        self._cancel_idle_timer_locked()
        if self._student is None:
            return False
        try:
            if self._router is not None:
                self._router.close()
        finally:
            self._prefix_cache.clear()
            self._last_ids.clear()
            vc = getattr(self._student, "_vision_cache", None)
            if vc is not None and hasattr(vc, "clear"):
                vc.clear()
            labels = getattr(self._student, "_labels", None)
            if isinstance(labels, dict):
                labels.clear()
            self._router = None
            self._backend = None
            self._student = None
            gc.collect()
            self._clear_mlx_cache()
            self._stats["unloads"] += 1
            if is_idle:
                self._stats["idle_unloads"] += 1
        return True

    def warmup(self) -> dict[str, Any]:
        """重みをオンデマンドで読み込み、状態を返す。"""
        if not self._pending.acquire(blocking=False):
            self._stats["busy"] += 1
            raise OnDemandBusy("同時要求の上限を超えました")
        try:
            with self._lock:
                self._ensure_loaded_locked()
                self._last_used = self._clock()
                return self.status()
        finally:
            self._pending.release()

    def decide(self, row: dict, task: str | None = None) -> er.Decision:
        """モデルを読み込まずに専門選択だけを確認する。"""
        if self.registry is not None:
            return er.select(row, self.registry.snapshot(), task=task, prefer=self.config.prefer)
        view = er.routing_view(row)
        feats = {"n_images": view["n_images"], **er.text_features(view["text"], view["ask"])}
        if task is not None:
            reason = f"explicit:{task}" if task == er.BASE else f"no_registry:{task}"
            return er.Decision(er.BASE, reason, "explicit", requested=task, features=feats)
        if self.config.adapter_dir:
            return er.Decision("adapter", "single_adapter", "auto", features=feats)
        return er.Decision(er.BASE, "no_registry:base", "auto", features=feats)

    def _student_adapter_key(self, student: Any) -> Any:
        lc = getattr(student, "lora_config", None)
        if lc is None:
            return ("base",)
        return ("adapter", self.config.adapter_dir or "", json.dumps(lc, sort_keys=True))

    def _vision_hit_count(self, student: Any) -> int:
        vc = getattr(student, "_vision_cache", None)
        return int(getattr(vc, "hits", 0)) if vc is not None else 0

    def _image_scope(self, student: Any, prep: dict) -> Any:
        pv = prep.get("pixel_values")
        if pv is None:
            return None
        key = prep.get("image_key")
        grid = _grid_tuple(prep.get("grid"))
        if key is not None:
            return ("img", key, grid)
        try:
            limits = (getattr(student, "min_pixels", 0), getattr(student, "max_pixels", 0))
            computed = image_key({"pixel_values": pv, "image_grid_thw": prep.get("grid")}, limits)
            return ("img", computed, grid)
        except Exception:
            # テスト用の非配列ダミーでは共有しない
            return ("opaque", id(pv))

    def _forward_and_readout(
        self,
        student: Any,
        prep: dict,
        *,
        adapter_key: Any,
        use_vision_cache: bool,
        reuse_prefix: bool,
    ) -> tuple[list[float], dict[str, Any]]:
        """前向き計算 + 接頭辞キャッシュ + 単発 cache=None 経路 + label_rows 読み出し。"""
        model = getattr(student, "model", None)
        if model is not None and getattr(model, "training", False):
            raise RuntimeError("OnDemandEngine は推論専用です（model.training が True）")

        # 注入された簡易モデルが lm / label_rows を持たない場合はそのまま predict() へフォールバック
        if not (
            isinstance(prep, dict)
            and hasattr(student, "lm")
            and hasattr(student, "label_rows")
            and model is not None
            and hasattr(model, "get_input_embeddings")
        ):
            v_before = self._vision_hit_count(student)
            p_shim = student.predict(prep, use_vision_cache=use_vision_cache)
            v_after = self._vision_hit_count(student)
            meta = {
                "vision_hit": v_after > v_before,
                "prefix_hit": False,
                "prefix_saved": False,
                "prefix_split": None,
                "single_shot_no_cache": False,
            }
            self._last_step_meta = meta
            if isinstance(p_shim, (list, tuple)):
                return [float(x) for x in p_shim], meta
            return p_shim, meta

        import mlx.core as mx

        ids = [int(x) for x in prep["ids"]]
        n = len(ids)
        if n <= 0:
            raise OnDemandInputError("空のプロンプトです")
        if self.config.max_model_len and n + 1 > self.config.max_model_len:
            raise OnDemandInputError(
                f"プロンプト長が上限を超えています: {n + 1} > {self.config.max_model_len}"
            )

        v_before = self._vision_hit_count(student)
        input_ids = mx.array([ids], dtype=mx.int32)
        if prep.get("pixel_values") is not None:
            kw: dict[str, Any] = {"image_grid_thw": prep["grid"]}
            if use_vision_cache:
                frozen = prep.get("frozen_image_features")
                if frozen is not None:
                    kw["cached_image_features"] = frozen
                elif hasattr(student, "_image_features"):
                    kw["cached_image_features"] = student._image_features(prep)
            feats = model.get_input_embeddings(input_ids, pixel_values=prep["pixel_values"], **kw)
        else:
            feats = model.get_input_embeddings(input_ids)
        v_after = self._vision_hit_count(student)

        emb = mx.stop_gradient(feats.inputs_embeds)
        pos = feats.position_ids
        if pos is None:
            pos = mx.arange(n, dtype=mx.int32)[None]
        if pos.ndim == 2:
            pos = mx.broadcast_to(pos[None], (3,) + tuple(pos.shape))

        img_scope = self._image_scope(student, prep)
        scope = (adapter_key, img_scope)

        use_prefix = self._prefix_cache.enabled and bool(reuse_prefix) and n > 1
        start = 0
        cache = None
        split: int | None = None
        prefix_hit = False
        prefix_saved = False
        single_shot_no_cache = False

        if use_prefix:
            entry = self._prefix_cache.match(scope, ids, pos=pos)
            if entry is not None:
                start = len(entry.prefix_ids)
                cache = _restore_cache(student.lm, entry.saved_state)
                prefix_hit = True
            else:
                prev = self._last_ids.get(scope)
                if prev is not None:
                    k = _common_prefix_len(prev, ids, n - 1)
                    if k >= self.config.prefix_min_tokens:
                        split = k
                if split is None:
                    hint = prep.get("_prefix_split_hint")
                    if hint is not None and self.config.prefix_min_tokens <= int(hint) < n:
                        split = int(hint)

        lm = student.lm
        if start == 0 and split is None and n <= self.config.prefill_chunk and self.config.single_shot_no_cache:
            h = lm.model(input_ids, inputs_embeds=emb, cache=None, position_ids=pos)
            single_shot_no_cache = True
            self._stats["single_shot_no_cache_calls"] += 1
        else:
            if cache is None:
                cache = lm.make_cache()
            bounds = [b for b in range(start, n, self.config.prefill_chunk)] + [n]
            if split is not None:
                bounds = sorted(set(bounds) | {split})
            h = None
            for s, e in zip(bounds[:-1], bounds[1:]):
                h = lm.model(
                    input_ids[:, s:e],
                    inputs_embeds=emb[:, s:e],
                    cache=cache,
                    position_ids=pos[..., s:e],
                )
                mx.eval(h)
                if split is not None and e == split:
                    saved_state, nbytes = _save_cache_state(cache)
                    pos_prefix = _copy_state_value(pos[..., :split])
                    _eval_arrays([pos_prefix])
                    prefix_saved = self._prefix_cache.put(
                        scope,
                        tuple(ids[:split]),
                        pos_prefix,
                        saved_state,
                        nbytes,
                    )

        if use_prefix:
            self._last_ids[scope] = tuple(ids)
            self._last_ids.move_to_end(scope)
            while len(self._last_ids) > 8:
                self._last_ids.popitem(last=False)

        hl = h[0, -1].astype(mx.float32)
        z = student.label_rows(prep) @ hl
        p = mx.softmax(z / prep["T"])
        mx.eval(p)
        p_shim = [float(x) for x in p.tolist()]
        meta = {
            "vision_hit": v_after > v_before,
            "prefix_hit": prefix_hit,
            "prefix_saved": prefix_saved,
            "prefix_split": split if prefix_saved else (start if prefix_hit else None),
            "single_shot_no_cache": single_shot_no_cache,
        }
        self._last_step_meta = meta
        return p_shim, meta

    def _predict_for_router(self, prep: dict, *, adapter_key: Any, use_vision_cache: bool) -> list[float]:
        p_shim, _ = self._forward_and_readout(
            self._student,
            prep,
            adapter_key=adapter_key,
            use_vision_cache=use_vision_cache,
            reuse_prefix=self._current_reuse_prefix,
        )
        return p_shim

    def _options_of(self, row: dict, prep: dict) -> list[str]:
        opts = row.get("options")
        if opts:
            return [str(o) for o in opts]
        names = prep.get("names")
        if names is not None:
            return [str(n) for n in names]
        return []

    def predict(
        self,
        row: dict,
        *,
        task: str | None = None,
        reuse_prefix: bool = True,
        use_vision_cache: bool = True,
        base_dir: str | None = None,
    ) -> dict[str, Any]:
        """文章またはローカル画像の定型確率を 1 件推論する（結果は row の options 順）。"""
        clean_row = validate_row(row, max_images=self.config.max_images, base_dir=base_dir)
        if not self._pending.acquire(blocking=False):
            self._stats["busy"] += 1
            raise OnDemandBusy("同時要求の上限を超えました")
        t0 = time.perf_counter()
        try:
            with self._lock:
                self._ensure_loaded_locked()
                student = self._student
                v_on = bool(use_vision_cache) and self.vision_cache_enabled
                self._last_step_meta = {}
                self._current_reuse_prefix = bool(reuse_prefix)

                def run_once():
                    if self._router is not None:
                        # prepare の結果を options/perm 取得にも使えるよう、直近 prep を取得する代わりに prepare 順を制御
                        # ExpertRouter.predict は prepare -> _switch -> predict を順に行う
                        captured: dict[str, Any] = {}
                        orig_prepare = self._backend.prepare

                        def capturing_prepare(r: dict) -> dict:
                            p = orig_prepare(r)
                            captured["prep"] = p
                            return p

                        self._backend.prepare = capturing_prepare
                        try:
                            p_shim, decision = self._router.predict(clean_row, task=task, use_vision_cache=v_on)
                        finally:
                            self._backend.prepare = orig_prepare
                        prep = captured["prep"]
                        meta = dict(self._last_step_meta)
                    else:
                        decision = self.decide(clean_row, task=task)
                        prep = student.prepare(clean_row)
                        if isinstance(prep, dict) and "_prefix_split_hint" not in prep:
                            hint = _compute_prefix_split_hint(student, clean_row, prep)
                            if hint is not None:
                                prep["_prefix_split_hint"] = hint
                        p_shim, meta = self._forward_and_readout(
                            student,
                            prep,
                            adapter_key=self._student_adapter_key(student),
                            use_vision_cache=v_on,
                            reuse_prefix=bool(reuse_prefix),
                        )

                    perm = prep.get("perm") if isinstance(prep, dict) else None
                    p_row = unpermute(p_shim, perm) if perm is not None else [float(x) for x in p_shim]
                    return prep, decision, meta, p_row

                if self.config.adaptive_resolution and clean_row.get("images") and hasattr(student, "max_pixels"):
                    from .vision_cascade import VisionCascade, input_view, resolution_context, should_escalate_probs
                    policy = VisionCascade.opt_in(student)
                    high = student.max_pixels
                    stage, reason, _, limit = policy._plan_input(input_view(clean_row), high)
                    if task == "operation":
                        stage, reason, limit = "high_direct", "explicit_operation", high
                    with resolution_context(student, limit):
                        prep, decision, meta, p_row = run_once()
                    if stage == "low_first":
                        retry, reason, _ = should_escalate_probs(p_row, policy.config)
                        if retry:
                            first_tokens = prep.get("n_tokens", 0)
                            del prep
                            prep, decision, meta, p_row = run_once()
                            meta["probe_tokens"] = first_tokens
                            stage = "escalated_high"
                        else:
                            stage = "low_accepted"
                    meta.update(resolution_stage=stage, resolution_reason=reason)
                else:
                    prep, decision, meta, p_row = run_once()
                options = self._options_of(clean_row, prep if isinstance(prep, dict) else {})
                n_tokens = int(prep.get("n_tokens", len(prep.get("ids", ())))) if isinstance(prep, dict) else 0
                self._stats["requests"] += 1
                self._last_used = self._clock()
                self._arm_idle_timer_locked()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "id": clean_row.get("id"),
                    "ok": True,
                    "p": p_row,
                    "options": options,
                    "decision": decision.to_dict(),
                    "cache": meta,
                    "n_tokens": n_tokens,
                    "ms": dt_ms,
                }
        except er.RouterBusy as exc:
            self._stats["busy"] += 1
            raise OnDemandBusy(str(exc)) from exc
        except OnDemandError:
            self._stats["errors"] += 1
            raise
        except Exception:
            self._stats["errors"] += 1
            raise
        finally:
            self._pending.release()

    def maybe_unload(self) -> bool:
        """アイドル時間を過ぎていれば重みとキャッシュを解放する。"""
        with self._lock:
            if self._student is None:
                return False
            idle_s = self.config.idle_unload_s
            if not idle_s or idle_s <= 0:
                return False
            if self._clock() - self._last_used < idle_s:
                return False
            return self._unload_locked(is_idle=True)

    def unload(self) -> bool:
        """即座に重みとキャッシュを解放する（次回推論で再ロード可能）。"""
        with self._lock:
            return self._unload_locked(is_idle=False)

    def close(self) -> None:
        """エンジンを終了し、全リソースを解放する。以後の推論は拒否する。"""
        with self._lock:
            self._closed = True
            self._unload_locked(is_idle=False)

    def status(self) -> dict[str, Any]:
        with self._lock:
            vision_stats = None
            if self._student is not None and hasattr(self._student, "_vision_cache"):
                vc = self._student._vision_cache
                if hasattr(vc, "stats"):
                    vision_stats = vc.stats()
            router_stats = dict(self._router.stats) if self._router is not None else None
            return {
                "loaded": self._student is not None,
                "closed": self._closed,
                "mlx_cache_limit_bytes": self._mlx_cache_limit_applied,
                "idle_unload_s": self.config.idle_unload_s,
                "config": asdict(self.config),
                "stats": dict(self._stats),
                "prefix_cache": self._prefix_cache.stats(),
                "vision_cache": vision_stats,
                "router": router_stats,
            }

    def __enter__(self) -> OnDemandEngine:
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False
