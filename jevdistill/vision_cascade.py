"""2 段階解像度カスケード推論（施策 4: 低解像度先読み → 低確信・細字数値・進捗などは高解像度へ）。

既定は高解像度維持（``CascadeConfig.enabled = False``）の明示オプトイン API。
既存の ``H2OStudent`` を変更せずに外側から包み、次を保証する:

1. **入力のみによる事前判定（リーク禁止）**:
   ``images``・``state``・``question``・``options``・``option_texts``・``option_keys``・``q``
   のみを抽出したサニタイズ済みビューで判定し、``gold``・``target``・``ref``・``eval_tags``・
   ``template``・``ui32`` 等は一切参照しない。
2. **キャッシュ混同の防止**:
   ``H2OStudent`` のメモリキャッシュ（``FeatureCache``）とディスクキャッシュ（``DiskFeatureCache``）は
   ``_image_features`` 実行時の ``(student.min_pixels, student.max_pixels)`` をキーに含める。
   そのため ``prepare`` と ``predict`` の両方を解像度ごとの ``resolution_context`` 内で実行し、
   低解像度特徴が高解像度キー（およびその逆）で登録・再利用されるのを防ぐ。
3. **例外時の設定復元**:
   解像度切り替えの前後で ``student.max_pixels`` / ``min_pixels``（および画像前処理器の対応属性）を
   保存し、``try ... finally`` で例外時を含め必ず元の値へ復元する。
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import math
import os
import re
import threading
import time
from typing import Any, Iterator, Mapping, Sequence

from . import h2o_eval, ui32
from .h2o_prompt import unpermute

DEFAULT_LOW_MAX_PIXELS = 393216
DEFAULT_HIGH_MAX_PIXELS = 1638400
DEFAULT_MIN_CONFIDENCE = 0.88
DEFAULT_MIN_MARGIN = 0.20
DEFAULT_CONF_THRESHOLDS = (0.80, 0.85, 0.88, 0.90, 0.95)
DEFAULT_PATCH_FACTOR = 32
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 判定・再前処理に使うことを許す入力欄のみ（正解・教師分布・タグは含めない）
INPUT_FIELDS = ("images", "state", "type", "question", "options", "option_texts", "option_keys", "q")
Q_INPUT_FIELDS = ("type", "instructions", "criteria", "response_format", "box")

_BOX_PATTERNS = tuple(
    re.compile(p, re.I)
    for p in (
        r"bbox_2d",
        r"box_2d",
        r"座標",
        r"バウンディングボックス",
        r"\bbounding\s*box\b",
        r"\bcoordinates?\b",
        r"領域の(?:位置|範囲|座標)",
    )
)

_PROGRESS_PATTERNS = tuple(
    re.compile(p, re.I)
    for p in (
        r"進捗",
        r"進み具合",
        r"プログレス",
        r"バーの長さ",
        r"ゲージ",
        r"メーター",
        r"達成率",
        r"完了率",
        r"割合",
        r"比率",
        r"パーセント",
        r"何割",
        r"何[%％]",
        r"(?:折れ線|棒|円)?グラフ",
        r"チャート",
        r"目盛り",
        r"スライダー",
        r"\bprogress(?:\s*bar)?\b",
        r"\bpercentage\b",
        r"\bpercent\b",
        r"\bgauge\b",
        r"\bmeter\b",
        r"\bchart\b",
        r"\bgraph\b",
        r"\bcompletion\s*rate\b",
        r"\bslider\b",
    )
)

_FINE_TEXT_OR_NUMBER_PATTERNS = tuple(
    re.compile(p, re.I)
    for p in (
        # 細字・文字読取
        r"細字",
        r"小さ(?:い|な)文字",
        r"細かい(?:文字|数字|数値)",
        r"極小",
        r"微細",
        r"文字を読",
        r"読み取",
        r"印字",
        r"領収書",
        r"請求書",
        r"明細",
        r"伝票",
        r"\bsmall\s*text\b",
        r"\bfine\s*print\b",
        r"\btiny\s*text\b",
        r"\breceipt\b",
        r"\binvoice\b",
        # 金額・数量・日時・時刻・比較などの厳密読取
        r"(?:請求|入金|合計|支払|残|総)?金額",
        r"請求額",
        r"入金額",
        r"予算",
        r"価格",
        r"値段",
        r"単価",
        r"残高",
        r"手数料",
        r"締切",
        r"締め切り",
        r"期限",
        r"日時",
        r"時刻",
        r"日付",
        r"最終更新",
        r"更新され",
        r"更新(?:日|時)",
        r"提出(?:日|時)",
        r"(?:注文|在庫|件|個|枚|残)数",
        r"(?:社員|電話|郵便|口座|管理|受付)番号",
        r"桁",
        r"一致して",
        r"超えて",
        r"未満",
        r"以上",
        r"以下",
        r"ちょうど",
        r"\d+(?:,\d{3})+",
        r"\d+(?:[.:/-]\d+)+",
        r"\d+\s*(?:円|個|件|枚|[%％]|ドル|時間|分|秒)",
        r"[$¥€£]\s*\d+",
        r"\b(?:amount|total|price|cost|budget|balance|deadline|due\s*date|timestamp|"
        r"updated\s*at|last\s*updated|quantity|stock|inventory|digits?|serial|postal|zip\s*code|"
        r"phone\s*number|account\s*number)\b",
        r"\b\d[\d,]*(?:\.\d+)?%",
    )
)


@dataclass(frozen=True)
class CascadeConfig:
    """2 段階解像度カスケードの設定。既定は ``enabled=False``（高解像度維持）。"""

    enabled: bool = False
    low_max_pixels: int = DEFAULT_LOW_MAX_PIXELS
    high_max_pixels: int | None = None
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    min_margin: float = DEFAULT_MIN_MARGIN
    max_entropy: float | None = None
    pre_escalate_fine_text: bool = True
    skip_if_image_not_larger: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled must be bool, got {self.enabled!r}")
        if isinstance(self.low_max_pixels, bool) or not isinstance(self.low_max_pixels, int) or self.low_max_pixels <= 0:
            raise ValueError(f"low_max_pixels must be a positive int, got {self.low_max_pixels!r}")
        if self.high_max_pixels is not None:
            if (
                isinstance(self.high_max_pixels, bool)
                or not isinstance(self.high_max_pixels, int)
                or self.high_max_pixels <= 0
            ):
                raise ValueError(f"high_max_pixels must be None or positive int, got {self.high_max_pixels!r}")
            if self.low_max_pixels > self.high_max_pixels:
                raise ValueError(
                    f"low_max_pixels ({self.low_max_pixels}) must be <= high_max_pixels ({self.high_max_pixels})"
                )
        for name, val, lo, hi in (
            ("min_confidence", self.min_confidence, 0.0, 1.0),
            ("min_margin", self.min_margin, 0.0, 1.0),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be finite float, got {val!r}")
            if not (lo <= float(val) <= hi):
                raise ValueError(f"{name} must be in [{lo}, {hi}], got {val!r}")
        if self.max_entropy is not None:
            if (
                isinstance(self.max_entropy, bool)
                or not isinstance(self.max_entropy, (int, float))
                or not math.isfinite(float(self.max_entropy))
                or float(self.max_entropy) < 0.0
            ):
                raise ValueError(f"max_entropy must be None or finite >= 0, got {self.max_entropy!r}")
        if not isinstance(self.pre_escalate_fine_text, bool):
            raise ValueError(f"pre_escalate_fine_text must be bool, got {self.pre_escalate_fine_text!r}")
        if not isinstance(self.skip_if_image_not_larger, bool):
            raise ValueError(f"skip_if_image_not_larger must be bool, got {self.skip_if_image_not_larger!r}")


@dataclass(frozen=True)
class CascadeDecision:
    """1 問ごとの解像度選択・エスカレーション記録。"""

    stage: str
    reason: str
    cues: tuple[str, ...] = ()
    low_max_pixels: int | None = None
    high_max_pixels: int | None = None
    used_max_pixels: int | None = None
    escalated: bool = False
    pre_escalated: bool = False
    passes: int = 1
    low_probs: list[float] | None = None
    low_confidence: float | None = None
    low_margin: float | None = None
    low_entropy: float | None = None
    high_probs: list[float] | None = None
    final_confidence: float | None = None
    low_n_tokens: int | None = None
    high_n_tokens: int | None = None
    low_ms: float | None = None
    high_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cues"] = list(self.cues)
        return d


# ------------------------------------------------------------------ 入力のみ抽出・事前判定（リーク禁止）
def sanitized_input_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """正解・教師分布・評価タグを完全に落とし、推論入力に必要な欄だけを写す。"""
    if not isinstance(row, Mapping):
        raise TypeError(f"row must be a mapping, got {type(row).__name__}")
    out: dict[str, Any] = {}
    for k in INPUT_FIELDS:
        if k not in row or row[k] is None:
            continue
        val = row[k]
        if k == "q" and isinstance(val, Mapping):
            q_clean: dict[str, Any] = {}
            for qk in Q_INPUT_FIELDS:
                if qk in val and val[qk] is not None:
                    qv = val[qk]
                    if qk == "criteria":
                        if isinstance(qv, Mapping):
                            q_clean[qk] = dict(qv)
                        elif isinstance(qv, (list, tuple)):
                            q_clean[qk] = list(qv)
                    elif qk == "response_format" and isinstance(qv, Mapping):
                        q_clean[qk] = dict(qv)
                    else:
                        q_clean[qk] = qv
            out[k] = q_clean
        elif k in ("images", "options", "option_texts", "option_keys") and isinstance(val, (list, tuple)):
            out[k] = list(val)
        else:
            out[k] = val
    return out


def input_view(row: Mapping[str, Any]) -> dict[str, Any]:
    """入力のみ（正解・タグ除外）からカスケード判定用のテキスト・画像情報を組み立てる。"""
    clean = sanitized_input_row(row)
    images = clean.get("images") or []
    if not isinstance(images, list):
        images = [images]
    ask_parts: list[str] = []
    opt_parts: list[str] = []
    state_parts: list[str] = []

    def collect(val: Any, dst: list[str]) -> None:
        if isinstance(val, str):
            dst.append(val)
        elif isinstance(val, (list, tuple)):
            for x in val:
                collect(x, dst)
        elif isinstance(val, Mapping):
            for k, v in val.items():
                collect(k, dst)
                collect(v, dst)

    collect(clean.get("state"), state_parts)
    collect(clean.get("question"), ask_parts)
    collect(clean.get("options"), opt_parts)
    collect(clean.get("option_texts"), opt_parts)
    q = clean.get("q")
    q_type = clean.get("type")
    has_box = False
    if isinstance(q, Mapping):
        q_type = q.get("type", q_type)
        collect(q.get("instructions"), ask_parts)
        collect(q.get("criteria"), opt_parts)
        if q.get("response_format") is not None or q.get("box") is not None:
            has_box = True
        if isinstance(q_type, str) and q_type.lower() in ("box", "bbox"):
            has_box = True

    return {
        "images": images,
        "n_images": len(images),
        "state": "\n".join(state_parts),
        "ask": "\n".join(ask_parts),
        "options_text": "\n".join(opt_parts),
        "q_type": q_type,
        "has_box": has_box,
        "clean_row": clean,
    }


_ACTION = re.compile(
    r"送信|送る|削除|消去|承認|認可|許可|拒否|申請|決済|支払|振込|購入|注文確定|公開|共有|実行|"
    r"ボタン|クリック|タップ|押[すせしさ]|取り消|取消|チェックボックス|同意|操作|"
    r"\b(?:send|submit|delete|remove|approve|authorize|allow|deny|confirm|pay|purchase|"
    r"publish|share|execute|button|click|tap|press|cancel|checkbox|consent)\b", re.I,
)


def detect_high_res_cues(view: Mapping[str, Any]) -> tuple[str, ...]:
    """サニタイズ済み入力ビューだけから、高解像度直行すべき手掛かりを検出する。"""
    cues: list[str] = []
    ask = str(view.get("ask", ""))
    all_text = f"{view.get('state', '')}\n{ask}\n{view.get('options_text', '')}"

    if _ACTION.search(all_text):
        cues.append("operation")
    if view.get("has_box") or any(p.search(all_text) for p in _BOX_PATTERNS):
        cues.append("box_or_coords")
    if any(p.search(ask) for p in _PROGRESS_PATTERNS):
        cues.append("progress_or_gauge")
    if any(p.search(ask) for p in _FINE_TEXT_OR_NUMBER_PATTERNS):
        cues.append("fine_text_or_numbers")
    return tuple(cues)


def _image_sizes(images: Sequence[Any]) -> list[tuple[int, int]] | None:
    """画像の幅・高さの組を返す。取得できない画像が 1 枚でもあれば None。"""
    if not images:
        return []
    sizes: list[tuple[int, int]] = []
    for item in images:
        if hasattr(item, "size") and isinstance(item.size, tuple) and len(item.size) == 2:
            sizes.append((int(item.size[0]), int(item.size[1])))
            continue
        if not isinstance(item, (str, os.PathLike)):
            return None
        path = os.fspath(item)
        if not os.path.isabs(path):
            path = os.path.join(_ROOT, path)
        if not os.path.isfile(path):
            return None
        try:
            from PIL import Image

            with Image.open(path) as im:
                sizes.append((int(im.size[0]), int(im.size[1])))
        except (ImportError, OSError):
            return None
    return sizes


def image_fits_low_res(images: Sequence[Any], low_max_pixels: int, patch_factor: int = DEFAULT_PATCH_FACTOR) -> bool:
    """全画像が patch_factor 切り上げ後でも low_max_pixels 以下に収まるか（縮小が起きないなら True）。"""
    sizes = _image_sizes(images)
    if not sizes:
        return False
    for w, h in sizes:
        if w <= 0 or h <= 0:
            return False
        w_up = ((w + patch_factor - 1) // patch_factor) * patch_factor
        h_up = ((h + patch_factor - 1) // patch_factor) * patch_factor
        if w_up * h_up > low_max_pixels:
            return False
    return True


# ------------------------------------------------------------------ 確率・確信度判定
def _validate_probs(probs: Sequence[float]) -> list[float]:
    if isinstance(probs, (str, bytes)) or not isinstance(probs, Sequence) or len(probs) == 0:
        raise ValueError(f"Expected non-empty probability sequence, got {probs!r}")
    out = [float(x) for x in probs]
    if any(not math.isfinite(x) or x < 0.0 for x in out):
        raise ValueError(f"Non-finite or negative probability in {out!r}")
    return out


def confidence_stats(probs: Sequence[float]) -> tuple[float, float, float, bool]:
    """(max_prob, top1_minus_top2_margin, entropy, has_top_tie) を返す。"""
    p = _validate_probs(probs)
    top = max(p)
    tie = sum(1 for x in p if x == top) > 1
    sp = sorted(p, reverse=True)
    margin = sp[0] - (sp[1] if len(sp) > 1 else 0.0)
    ent = -sum(x * math.log(x) for x in p if x > 0.0)
    return top, margin, ent, tie


def should_escalate_probs(probs: Sequence[float], config: CascadeConfig) -> tuple[bool, str, tuple[float, float, float]]:
    """低解像度予測の確率分布から高解像度への再推論が必要か判定する。"""
    top, margin, ent, tie = confidence_stats(probs)
    if tie:
        return True, "tie_top_prob", (top, margin, ent)
    if top < float(config.min_confidence):
        return True, "low_confidence", (top, margin, ent)
    if float(config.min_margin) > 0.0 and margin < float(config.min_margin):
        return True, "low_margin", (top, margin, ent)
    if config.max_entropy is not None and ent > float(config.max_entropy):
        return True, "high_entropy", (top, margin, ent)
    return False, "confident_low_res", (top, margin, ent)


# ------------------------------------------------------------------ 解像度切替と例外復元
def _unwrap_student(predictor: Any) -> Any:
    cur = predictor
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if hasattr(cur, "max_pixels"):
            return cur
        nxt = getattr(cur, "_student", None)
        if nxt is None:
            nxt = getattr(cur, "student", None)
        cur = nxt
    return predictor


@contextmanager
def resolution_context(
    student: Any,
    max_pixels: int,
    min_pixels: int | None = None,
) -> Iterator[None]:
    """``student.max_pixels`` / ``min_pixels`` を一時変更し、正常・例外を問わず必ず復元する。"""
    if isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels <= 0:
        raise ValueError(f"max_pixels must be a positive int, got {max_pixels!r}")
    if min_pixels is not None and (isinstance(min_pixels, bool) or not isinstance(min_pixels, int) or min_pixels < 0):
        raise ValueError(f"min_pixels must be a non-negative int, got {min_pixels!r}")

    target = _unwrap_student(student)
    had_max = hasattr(target, "max_pixels")
    orig_max = getattr(target, "max_pixels", None)
    had_min = hasattr(target, "min_pixels")
    orig_min = getattr(target, "min_pixels", None)

    ip = getattr(getattr(target, "processor", None), "image_processor", None)
    had_ip_max = ip is not None and hasattr(ip, "max_pixels")
    orig_ip_max = getattr(ip, "max_pixels", None) if had_ip_max else None
    had_ip_min = ip is not None and hasattr(ip, "min_pixels")
    orig_ip_min = getattr(ip, "min_pixels", None) if had_ip_min else None

    try:
        target.max_pixels = int(max_pixels)
        if min_pixels is not None:
            target.min_pixels = int(min_pixels)
        elif had_min and isinstance(orig_min, int) and not isinstance(orig_min, bool) and orig_min > int(max_pixels):
            target.min_pixels = int(max_pixels)
        yield
    finally:
        if had_max:
            target.max_pixels = orig_max
        elif hasattr(target, "max_pixels"):
            delattr(target, "max_pixels")
        if had_min:
            target.min_pixels = orig_min
        elif hasattr(target, "min_pixels"):
            delattr(target, "min_pixels")
        if had_ip_max and getattr(ip, "max_pixels", None) != orig_ip_max:
            ip.max_pixels = orig_ip_max
        if had_ip_min and getattr(ip, "min_pixels", None) != orig_ip_min:
            ip.min_pixels = orig_ip_min


# ------------------------------------------------------------------ オプトインラッパ API
class VisionCascade:
    """``H2OStudent``（または ``ImageRoute``）を包む 2 段階解像度カスケードのオプトイン API。

    既定は ``enabled=False``（高解像度維持）。``enabled=True`` または
    ``CascadeConfig(enabled=True, ...)`` を明示指定したときだけ低解像度先読みを行う。
    ``prepare`` / ``predict`` は ``h2o_eval.run`` と互換、``predict_row`` は行単位の詳細取得用。
    """

    def __init__(
        self,
        predictor: Any,
        config: CascadeConfig | None = None,
        *,
        enabled: bool | None = None,
    ) -> None:
        base_cfg = config if config is not None else CascadeConfig()
        if enabled is not None:
            base_cfg = CascadeConfig(
                enabled=bool(enabled),
                low_max_pixels=base_cfg.low_max_pixels,
                high_max_pixels=base_cfg.high_max_pixels,
                min_confidence=base_cfg.min_confidence,
                min_margin=base_cfg.min_margin,
                max_entropy=base_cfg.max_entropy,
                pre_escalate_fine_text=base_cfg.pre_escalate_fine_text,
                skip_if_image_not_larger=base_cfg.skip_if_image_not_larger,
            )
        self._predictor = predictor
        self._student = _unwrap_student(predictor)
        self.config = base_cfg
        self._lock = threading.RLock()
        self.last_decision: CascadeDecision | None = None
        self.stats: dict[str, Any] = {
            "requests": 0,
            "by_stage": {},
            "escalated": 0,
            "pre_escalated": 0,
            "low_accepted": 0,
        }

    @classmethod
    def opt_in(cls, predictor: Any, **kwargs: Any) -> "VisionCascade":
        """カスケードを有効化したインスタンスを作る簡易コンストラクタ。"""
        return cls(predictor, CascadeConfig(enabled=True, **kwargs))

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def _effective_high_max_pixels(self) -> int:
        if self.config.high_max_pixels is not None:
            return int(self.config.high_max_pixels)
        cur = getattr(self._student, "max_pixels", None)
        if isinstance(cur, int) and not isinstance(cur, bool) and cur > 0:
            return cur
        return DEFAULT_HIGH_MAX_PIXELS

    def _check_inference(self) -> None:
        model = getattr(self._student, "model", None)
        if getattr(model, "training", False):
            raise RuntimeError("VisionCascade is for inference only (model.training is True)")

    def _plan_input(self, view: Mapping[str, Any], high_max: int) -> tuple[str, str, tuple[str, ...], int]:
        if view["n_images"] == 0:
            return "text_only", "no_images", (), high_max
        if not self.config.enabled:
            return "disabled_high", "cascade_disabled", (), high_max
        cues = detect_high_res_cues(view)
        if self.config.pre_escalate_fine_text and cues:
            return "high_direct", "pre_escalate:" + "+".join(cues), cues, high_max
        if self.config.low_max_pixels >= high_max:
            return "high_direct", "low_not_smaller_than_high", cues, high_max
        if self.config.skip_if_image_not_larger and image_fits_low_res(view["images"], self.config.low_max_pixels):
            return "native_small_image", "image_fits_low_res", cues, high_max
        return "low_first", "low_res_probe", cues, self.config.low_max_pixels

    def _record_decision(self, dec: CascadeDecision) -> CascadeDecision:
        self.last_decision = dec
        self.stats["requests"] += 1
        by = self.stats["by_stage"]
        by[dec.stage] = by.get(dec.stage, 0) + 1
        if dec.escalated:
            self.stats["escalated"] += 1
        if dec.pre_escalated:
            self.stats["pre_escalated"] += 1
        if dec.stage == "low_accepted":
            self.stats["low_accepted"] += 1
        return dec

    def _prepare_at(self, row: Mapping[str, Any], target_max_pixels: int) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        orig_min = getattr(self._student, "min_pixels", None)
        eff_min = min(orig_min, target_max_pixels) if isinstance(orig_min, int) and not isinstance(orig_min, bool) else None
        with resolution_context(self._student, target_max_pixels, eff_min):
            prep = self._predictor.prepare(row)
        ms = (time.perf_counter() - t0) * 1000.0
        return prep, ms

    def _predict_at(
        self,
        prep: Mapping[str, Any],
        target_max_pixels: int,
        target_min_pixels: int | None,
        use_vision_cache: bool,
    ) -> tuple[list[float], float]:
        t0 = time.perf_counter()
        with resolution_context(self._student, target_max_pixels, target_min_pixels):
            probs = self._predictor.predict(prep, use_vision_cache=use_vision_cache)
        ms = (time.perf_counter() - t0) * 1000.0
        return _validate_probs(probs), ms

    def prepare(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """行を前処理して返す（``h2o_eval.run`` 互換）。``student.max_pixels`` は変更後必ず復元する。"""
        with self._lock:
            self._check_inference()
            view = input_view(row)
            high_max = self._effective_high_max_pixels()
            plan, reason, cues, target_max = self._plan_input(view, high_max)
            t0 = time.perf_counter()
            orig_min = getattr(self._student, "min_pixels", None)
            eff_min = min(orig_min, target_max) if isinstance(orig_min, int) and not isinstance(orig_min, bool) else None
            with resolution_context(self._student, target_max, eff_min):
                prep = self._predictor.prepare(row)
            prep_ms = (time.perf_counter() - t0) * 1000.0
            prep["_vision_cascade"] = {
                "plan": plan,
                "reason": reason,
                "cues": cues,
                "low_max_pixels": self.config.low_max_pixels if self.config.enabled else None,
                "high_max_pixels": high_max,
                "stage_max_pixels": target_max,
                "stage_min_pixels": eff_min,
                "prep_ms": prep_ms,
                "clean_row": view["clean_row"] if plan == "low_first" else None,
            }
            return prep

    def predict(self, prep: Mapping[str, Any], use_vision_cache: bool = False) -> list[float]:
        """前処理済み ``prep`` を推論し、shim 順の確率リストを返す。詳細は ``self.last_decision``。"""
        with self._lock:
            self._check_inference()
            meta = prep.get("_vision_cascade")
            if meta is None:
                high_max = self._effective_high_max_pixels()
                t0 = time.perf_counter()
                probs = _validate_probs(self._predictor.predict(prep, use_vision_cache=use_vision_cache))
                ms = (time.perf_counter() - t0) * 1000.0
                top, _, _, _ = confidence_stats(probs)
                stage = "text_only" if prep.get("pixel_values") is None else "external_prep"
                self._record_decision(
                    CascadeDecision(
                        stage=stage,
                        reason="external_prep",
                        high_max_pixels=high_max,
                        used_max_pixels=getattr(self._student, "max_pixels", high_max),
                        final_confidence=top,
                        high_probs=probs if stage != "text_only" else None,
                        high_n_tokens=prep.get("n_tokens"),
                        high_ms=ms,
                    )
                )
                return probs

            plan = meta["plan"]
            high_max = meta["high_max_pixels"]
            low_max = meta["low_max_pixels"]
            cues = tuple(meta["cues"])

            if plan != "low_first":
                p, pred_ms = self._predict_at(
                    prep, meta["stage_max_pixels"], meta["stage_min_pixels"], use_vision_cache
                )
                total_ms = meta["prep_ms"] + pred_ms
                top, _, _, _ = confidence_stats(p)
                is_text = plan == "text_only"
                self._record_decision(
                    CascadeDecision(
                        stage=plan,
                        reason=meta["reason"],
                        cues=cues,
                        low_max_pixels=low_max,
                        high_max_pixels=high_max,
                        used_max_pixels=meta["stage_max_pixels"],
                        escalated=False,
                        pre_escalated=(plan == "high_direct" and meta["reason"].startswith("pre_escalate:")),
                        passes=1,
                        high_probs=None if is_text else p,
                        final_confidence=top,
                        high_n_tokens=prep.get("n_tokens"),
                        high_ms=total_ms,
                    )
                )
                return p

            # 1 段目: 低解像度
            p_low, pred_low_ms = self._predict_at(
                prep, meta["stage_max_pixels"], meta["stage_min_pixels"], use_vision_cache
            )
            low_total_ms = meta["prep_ms"] + pred_low_ms
            low_n_tokens = prep.get("n_tokens")
            escalate, reason, (top, margin, ent) = should_escalate_probs(p_low, self.config)
            if not escalate:
                self._record_decision(
                    CascadeDecision(
                        stage="low_accepted",
                        reason=reason,
                        cues=cues,
                        low_max_pixels=low_max,
                        high_max_pixels=high_max,
                        used_max_pixels=meta["stage_max_pixels"],
                        escalated=False,
                        pre_escalated=False,
                        passes=1,
                        low_probs=p_low,
                        low_confidence=top,
                        low_margin=margin,
                        low_entropy=ent,
                        final_confidence=top,
                        low_n_tokens=low_n_tokens,
                        low_ms=low_total_ms,
                    )
                )
                return p_low

            # 2 段目: 高解像度で再前処理 + 再推論
            clean_row = meta["clean_row"]
            prep_high, prep_high_ms = self._prepare_at(clean_row, high_max)
            orig_min = getattr(self._student, "min_pixels", None)
            high_min = min(orig_min, high_max) if isinstance(orig_min, int) and not isinstance(orig_min, bool) else None
            p_high, pred_high_ms = self._predict_at(prep_high, high_max, high_min, use_vision_cache)
            high_total_ms = prep_high_ms + pred_high_ms
            high_top, _, _, _ = confidence_stats(p_high)
            self._record_decision(
                CascadeDecision(
                    stage="escalated_high",
                    reason=reason,
                    cues=cues,
                    low_max_pixels=low_max,
                    high_max_pixels=high_max,
                    used_max_pixels=high_max,
                    escalated=True,
                    pre_escalated=False,
                    passes=2,
                    low_probs=p_low,
                    low_confidence=top,
                    low_margin=margin,
                    low_entropy=ent,
                    high_probs=p_high,
                    final_confidence=high_top,
                    low_n_tokens=low_n_tokens,
                    high_n_tokens=prep_high.get("n_tokens"),
                    low_ms=low_total_ms,
                    high_ms=high_total_ms,
                )
            )
            return p_high

    def predict_row(self, row: Mapping[str, Any], use_vision_cache: bool = False) -> tuple[list[float], CascadeDecision]:
        """行単位の明示 API。行順（``row["gold"]`` 順）の確率分布と ``CascadeDecision`` を返す。"""
        with self._lock:
            prep = self.prepare(row)
            p_shim = self.predict(prep, use_vision_cache=use_vision_cache)
            perm = prep.get("perm")
            if perm is None:
                return p_shim, self.last_decision
            p_row = unpermute(p_shim, perm)
            dec = self.last_decision
            if dec is not None:
                dec = CascadeDecision(
                    stage=dec.stage,
                    reason=dec.reason,
                    cues=dec.cues,
                    low_max_pixels=dec.low_max_pixels,
                    high_max_pixels=dec.high_max_pixels,
                    used_max_pixels=dec.used_max_pixels,
                    escalated=dec.escalated,
                    pre_escalated=dec.pre_escalated,
                    passes=dec.passes,
                    low_probs=unpermute(dec.low_probs, perm) if dec.low_probs is not None else None,
                    low_confidence=dec.low_confidence,
                    low_margin=dec.low_margin,
                    low_entropy=dec.low_entropy,
                    high_probs=unpermute(dec.high_probs, perm) if dec.high_probs is not None else None,
                    final_confidence=dec.final_confidence,
                    low_n_tokens=dec.low_n_tokens,
                    high_n_tokens=dec.high_n_tokens,
                    low_ms=dec.low_ms,
                    high_ms=dec.high_ms,
                )
            return p_row, dec


def predict_with_cascade(
    predictor: Any,
    row: Mapping[str, Any],
    *,
    config: CascadeConfig | None = None,
    enabled: bool = False,
    use_vision_cache: bool = False,
) -> tuple[list[float], CascadeDecision]:
    """明示オプトイン関数（既定 ``enabled=False`` で高解像度維持）。"""
    cascade = VisionCascade(predictor, config=config, enabled=enabled)
    return cascade.predict_row(row, use_vision_cache=use_vision_cache)


# ------------------------------------------------------------------ 比較・高確信誤答・ペア退行・速度・校正指標
def _calibration_details(ps: Sequence[Sequence[float]], gs: Sequence[Sequence[float]], n_bins: int = 15) -> dict[str, Any]:
    if not ps:
        return {"n": 0}
    base = h2o_eval._metrics(ps, gs)
    bins: dict[int, list[tuple[float, float]]] = defaultdict(list)
    confs: list[float] = []
    hits: list[float] = []
    for p, g in zip(ps, gs):
        conf = max(p)
        hit = 1.0 if h2o_eval.correct(p, g) else 0.0
        confs.append(conf)
        hits.append(hit)
        bins[min(int(conf * n_bins), n_bins - 1)].append((conf, hit))

    rel_bins = []
    mce = 0.0
    for b in sorted(bins):
        items = bins[b]
        avg_c = sum(c for c, _ in items) / len(items)
        avg_a = sum(a for _, a in items) / len(items)
        gap = abs(avg_c - avg_a)
        mce = max(mce, gap)
        rel_bins.append({
            "bin": b,
            "range": [round(b / n_bins, 4), round((b + 1) / n_bins, 4)],
            "count": len(items),
            "avg_conf": avg_c,
            "acc": avg_a,
            "gap": avg_c - avg_a,
        })
    mean_conf = sum(confs) / len(confs)
    return {
        **base,
        "mce": mce,
        "mean_confidence": mean_conf,
        "confidence_gap": mean_conf - base["acc"],
        "reliability_bins": rel_bins,
    }


def _high_conf_error_stats(
    recs: Sequence[Mapping[str, Any]],
    thresholds: Sequence[float],
) -> dict[str, dict[str, Any]]:
    n = len(recs)
    out: dict[str, dict[str, Any]] = {}
    for t in thresholds:
        key = f"{t:.2f}"
        hc = [r for r in recs if max(r["p"]) >= t]
        err = [r for r in hc if not h2o_eval.correct(r["p"], r["gold"])]
        out[key] = {
            "threshold": float(t),
            "high_conf_count": len(hc),
            "high_conf_rate": (len(hc) / n) if n else 0.0,
            "high_conf_errors": len(err),
            "high_conf_error_rate": (len(err) / n) if n else 0.0,
            "error_within_high_conf": (len(err) / len(hc)) if hc else 0.0,
            "error_ids": [r["id"] for r in err],
        }
    return out


def _latency_summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "total_ms": 0.0}
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "p50": h2o_eval.pct(list(values), 0.5),
        "p95": h2o_eval.pct(list(values), 0.95),
        "total_ms": sum(values),
    }


def _validate_record_pair(base_records: Sequence[Mapping[str, Any]], cand_records: Sequence[Mapping[str, Any]]) -> None:
    if len(base_records) != len(cand_records):
        raise ValueError(f"Record count mismatch: base={len(base_records)} cand={len(cand_records)}")
    if not base_records:
        raise ValueError("Empty records")
    seen_ids: set[str] = set()
    for b, c in zip(base_records, cand_records):
        if b["id"] != c["id"]:
            raise ValueError(f"Row id mismatch: base={b['id']!r} cand={c['id']!r}")
        if b["id"] in seen_ids:
            raise ValueError(f"Duplicate row id: {b['id']!r}")
        seen_ids.add(b["id"])
        if b.get("gold") != c.get("gold"):
            raise ValueError(f"Gold mismatch for {b['id']!r}")
        if b.get("gold") is None:
            raise ValueError(f"Missing gold for {b['id']!r}")
        for side, rec in (("base", b), ("cand", c)):
            p = _validate_probs(rec["p"])
            if len(p) != len(rec["gold"]):
                raise ValueError(f"{side} probability length mismatch on {rec['id']!r}")
            if abs(sum(p) - 1.0) > 1e-4:
                raise ValueError(f"{side} probability sum != 1 on {rec['id']!r}: {sum(p)}")


def compare_cascade_runs(
    base_records: Sequence[Mapping[str, Any]],
    cand_records: Sequence[Mapping[str, Any]],
    *,
    conf_thresholds: Sequence[float] = DEFAULT_CONF_THRESHOLDS,
    primary_conf_threshold: float = DEFAULT_MIN_CONFIDENCE,
) -> dict[str, Any]:
    """高解像度基準（base）とカスケード候補（cand）の比較指標を集計する。"""
    _validate_record_pair(base_records, cand_records)
    thresholds = tuple(sorted({float(t) for t in (*conf_thresholds, primary_conf_threshold)}))
    primary_key = f"{float(primary_conf_threshold):.2f}"

    base_cal = _calibration_details([r["p"] for r in base_records], [r["gold"] for r in base_records])
    cand_cal = _calibration_details([r["p"] for r in cand_records], [r["gold"] for r in cand_records])
    base_hc = _high_conf_error_stats(base_records, thresholds)
    cand_hc = _high_conf_error_stats(cand_records, thresholds)

    row_regressions: list[str] = []
    row_improvements: list[str] = []
    new_high_conf_errors: list[str] = []
    overconfident_escapes: list[str] = []
    overconfident_high_conf_escapes: list[str] = []
    abs_dps: list[float] = []
    flips = 0

    pairs_base: dict[str, list[bool]] = defaultdict(list)
    pairs_cand: dict[str, list[bool]] = defaultdict(list)
    groups: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any], bool, bool]]] = defaultdict(list)
    templates: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any], bool, bool]]] = defaultdict(list)

    stage_counts: dict[str, int] = defaultdict(int)
    image_rows = 0
    escalated_count = 0
    pre_escalated_count = 0
    low_accepted_count = 0
    high_res_used_count = 0

    for b, c in zip(base_records, cand_records):
        b_ok = h2o_eval.correct(b["p"], b["gold"])
        c_ok = h2o_eval.correct(c["p"], c["gold"])
        if b_ok and not c_ok:
            row_regressions.append(b["id"])
        elif not b_ok and c_ok:
            row_improvements.append(b["id"])

        c_conf = max(c["p"])
        b_conf = max(b["p"])
        if not c_ok and c_conf >= primary_conf_threshold and (b_ok or b_conf < primary_conf_threshold):
            new_high_conf_errors.append(b["id"])

        dec = c.get("decision") or {}
        stage = dec.get("stage", "unknown")
        stage_counts[stage] += 1
        if b.get("has_image", True):
            image_rows += 1
        if dec.get("escalated"):
            escalated_count += 1
        if dec.get("pre_escalated"):
            pre_escalated_count += 1
        if stage == "low_accepted":
            low_accepted_count += 1
            if b_ok and not c_ok:
                overconfident_escapes.append(b["id"])
                if c_conf >= primary_conf_threshold:
                    overconfident_high_conf_escapes.append(b["id"])
        if stage in ("high_direct", "escalated_high", "native_small_image", "disabled_high"):
            high_res_used_count += 1

        dp = max(abs(x - y) for x, y in zip(b["p"], c["p"]))
        abs_dps.append(dp)
        if b["p"].index(max(b["p"])) != c["p"].index(max(c["p"])):
            flips += 1

        if b.get("pair_id"):
            pairs_base[b["pair_id"]].append(b_ok)
            pairs_cand[b["pair_id"]].append(c_ok)

        row_tags = list(b.get("eval_tags") or [])
        if b.get("heldout_template"):
            row_tags.append("heldout_template")
        if b.get("heldout_font"):
            row_tags.append("heldout_font")
        for tag in sorted(set(row_tags)):
            groups[tag].append((b, c, b_ok, c_ok))
        tmpl = b.get("template") or "unknown"
        templates[tmpl].append((b, c, b_ok, c_ok))

    full_pair_ids = [pid for pid, vals in pairs_base.items() if len(vals) == 2 and len(pairs_cand[pid]) == 2]
    pair_regressions = [pid for pid in full_pair_ids if all(pairs_base[pid]) and not all(pairs_cand[pid])]
    pair_improvements = [pid for pid in full_pair_ids if not all(pairs_base[pid]) and all(pairs_cand[pid])]
    base_pair_acc = (sum(all(pairs_base[pid]) for pid in full_pair_ids) / len(full_pair_ids)) if full_pair_ids else None
    cand_pair_acc = (sum(all(pairs_cand[pid]) for pid in full_pair_ids) / len(full_pair_ids)) if full_pair_ids else None

    def summarize_slice(items: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], bool, bool]]) -> dict[str, Any]:
        n_s = len(items)
        b_acc = sum(x[2] for x in items) / n_s
        c_acc = sum(x[3] for x in items) / n_s
        regs = [x[0]["id"] for x in items if x[2] and not x[3]]
        hc_err = [x[1]["id"] for x in items if not x[3] and max(x[1]["p"]) >= primary_conf_threshold]
        esc = sum(1 for x in items if (x[1].get("decision") or {}).get("escalated"))
        pre = sum(1 for x in items if (x[1].get("decision") or {}).get("pre_escalated"))
        low_only = sum(1 for x in items if (x[1].get("decision") or {}).get("stage") == "low_accepted")
        return {
            "n": n_s,
            "base_acc": b_acc,
            "cand_acc": c_acc,
            "acc_diff": c_acc - b_acc,
            "regressions": regs,
            "high_conf_errors": hc_err,
            "escalation_rate": esc / n_s,
            "pre_escalation_rate": pre / n_s,
            "low_only_rate": low_only / n_s,
        }

    base_ms = _latency_summary([float(r["ms"]) for r in base_records if r.get("ms") is not None])
    cand_ms = _latency_summary([float(r["ms"]) for r in cand_records if r.get("ms") is not None])
    base_toks = _latency_summary([float(r["n_tokens"]) for r in base_records if r.get("n_tokens") is not None])
    cand_toks = _latency_summary([float(r["n_tokens"]) for r in cand_records if r.get("n_tokens") is not None])

    speed = {
        "base_ms": base_ms,
        "cand_ms": cand_ms,
        "base_tokens": base_toks,
        "cand_tokens": cand_toks,
        "speedup_mean": (base_ms["mean"] / cand_ms["mean"]) if (base_ms["mean"] and cand_ms["mean"]) else None,
        "speedup_p50": (base_ms["p50"] / cand_ms["p50"]) if (base_ms["p50"] and cand_ms["p50"]) else None,
        "speedup_p95": (base_ms["p95"] / cand_ms["p95"]) if (base_ms["p95"] and cand_ms["p95"]) else None,
        "latency_reduction_pct": (
            (1.0 - cand_ms["mean"] / base_ms["mean"]) * 100.0 if (base_ms["mean"] and cand_ms["mean"]) else None
        ),
    }

    denom = image_rows or len(cand_records)
    cascade_rates = {
        "n_total": len(cand_records),
        "n_images": image_rows,
        "stage_counts": dict(sorted(stage_counts.items())),
        "escalation_rate": escalated_count / denom,
        "pre_escalation_rate": pre_escalated_count / denom,
        "low_only_rate": low_accepted_count / denom,
        "high_res_rate": high_res_used_count / denom,
    }

    ui32_summary = None
    if all(r.get("ui32") is not None for r in base_records):
        b_items = [dict(id=r["id"], gold=r["gold"], p=r["p"], ui32=r["ui32"]) for r in base_records]
        c_items = [dict(id=r["id"], gold=r["gold"], p=r["p"], ui32=r["ui32"]) for r in cand_records]
        ui32_summary = {
            "base": ui32.summarize(b_items),
            "cand": ui32.summarize(c_items),
            "changes": ui32.compare(b_items, c_items),
        }

    checks = {
        "acc_maintained": cand_cal["acc"] >= base_cal["acc"],
        "no_pair_regressions": len(pair_regressions) == 0,
        "no_new_high_conf_errors": len(new_high_conf_errors) == 0,
        "no_overconfident_low_res_escapes": len(overconfident_escapes) == 0,
        "ece_maintained": (cand_cal["ece"] - base_cal["ece"]) <= 0.01,
        "faster_mean": bool(speed["speedup_mean"] and speed["speedup_mean"] > 1.0),
        "faster_p50": bool(speed["speedup_p50"] and speed["speedup_p50"] > 1.0),
    }
    if ui32_summary is not None:
        ch = ui32_summary["changes"]
        checks["ui32_clean"] = not any(ch[k] for k in ("regressions", "unit_regressions", "new_order_flips", "new_color_flips"))

    quality_pass = (
        checks["acc_maintained"]
        and checks["no_pair_regressions"]
        and checks["no_new_high_conf_errors"]
        and checks["no_overconfident_low_res_escapes"]
        and checks["ece_maintained"]
        and checks.get("ui32_clean", True)
    )
    gate_status = "pass" if quality_pass and checks["faster_p50"] else ("pass_no_speedup" if quality_pass else "reject")

    return {
        "n": len(base_records),
        "primary_conf_threshold": float(primary_conf_threshold),
        "base_calibration": base_cal,
        "cand_calibration": cand_cal,
        "delta_calibration": {
            "acc_diff": cand_cal["acc"] - base_cal["acc"],
            "nll_diff": cand_cal["nll"] - base_cal["nll"],
            "brier_diff": cand_cal["brier"] - base_cal["brier"],
            "ece_diff": cand_cal["ece"] - base_cal["ece"],
            "mce_diff": cand_cal["mce"] - base_cal["mce"],
            "confidence_gap_diff": cand_cal["confidence_gap"] - base_cal["confidence_gap"],
        },
        "high_confidence_errors": {
            "primary_threshold": float(primary_conf_threshold),
            "base": base_hc,
            "cand": cand_hc,
            "base_primary_errors": base_hc[primary_key]["high_conf_errors"],
            "cand_primary_errors": cand_hc[primary_key]["high_conf_errors"],
            "new_high_conf_errors": new_high_conf_errors,
            "overconfident_low_res_escapes": overconfident_escapes,
            "overconfident_high_conf_low_res_escapes": overconfident_high_conf_escapes,
        },
        "regressions": {
            "row_regressions": row_regressions,
            "row_improvements": row_improvements,
            "pairs_total": len(full_pair_ids),
            "base_pair_acc": base_pair_acc,
            "cand_pair_acc": cand_pair_acc,
            "pair_acc_diff": (cand_pair_acc - base_pair_acc) if (base_pair_acc is not None and cand_pair_acc is not None) else None,
            "pair_regressions": pair_regressions,
            "pair_improvements": pair_improvements,
        },
        "subgroups": {k: summarize_slice(v) for k, v in sorted(groups.items())},
        "by_template": {k: summarize_slice(v) for k, v in sorted(templates.items())},
        "speed": speed,
        "cascade": cascade_rates,
        "probability_drift": {
            "max_abs_dp": max(abs_dps),
            "mean_abs_dp": sum(abs_dps) / len(abs_dps),
            "p95_abs_dp": h2o_eval.pct(abs_dps, 0.95),
            "flip_count": flips,
            "flip_rate": flips / len(base_records),
        },
        "ui32": ui32_summary,
        "gate": {"status": gate_status, "quality_pass": quality_pass, "checks": checks},
    }
