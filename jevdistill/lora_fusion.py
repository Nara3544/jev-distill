"""H2OStudent 向け推論限定・明示オプトインの画像 LoRA 融合（施策 2）。

目的:
  `runs/architecture-review-gemini/report.md` §4 (1B) / §5 (施策 2) に基づき、
  画像推論で unfused LoRA（200 モジュール・追加 400 回行列積）が招く遅延をなくすため、
  `LoRALinear.fuse(dequantize=False)` 相当の処理で 8bit 重みへ事前融合し、
  文字のみの要求（`pixel_values is None`）では元の未改変 8bit 線形層へ完全復元する。

設計原則:
  1. **明示オプトイン**: import するだけでは `H2OStudent` / `ImageRoute` を一切変えない。
     `LoraFusionConfig(enabled=True)` / `FusedImageRoute(..., enabled=True)` /
     `build_image_route(..., fuse=True)` / `lora_fusion_context(..., enabled=True)`
     を明示したときのみ 8bit 再量子化を伴う融合を行う。
  2. **推論限定**: `student.model.training` が True の場合は構築・前処理・推論を拒否する。
  3. **MLX 8bit 再量子化の精度差を前提**: `dequantize=False` で一度 BF16 逆量子化＋加算後に
     8bit へ再量子化するため、未融合 LoRA とは微小な確率差（`max_abs_dp > 0`）が生じる前提で扱う。
  4. **原本非破壊・文字要求時の完全復元**: 元の `nn.QuantizedLinear` / `nn.Linear` 配列と
     ディスク上の `models/`・`adapter_dir` を書き換えず、文字要求時は元の線形層インスタンスへ戻す。
  5. **例外時復元**: 融合中・切替中・推論中のいずれで例外が起きても全層を元の線形層へ戻し、
     復元自体に失敗した場合は壊れた状態（`LoraFusionBrokenError`）として以後の推論を止める。
  6. **追加メモリ対策**: 1 モジュールずつ逐次融合＋即 `mx.eval`、融合後の未融合 LoRA 重み解放、
     定期 `mx.clear_cache()`、任意の `cache_limit_bytes`、および一時ファイル退避型
     `memory_mode="disk"` を備える。
  7. **基盤・アダプタ照合**: `.h2o_revision`・`base_model_dir`・層数・safetensors ヘッダ・
     テンソル名・rank・モジュール数・形状・有限性を融合前に厳格検査する。
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gc
import os
import tempfile
import threading
import time
from typing import Any, Iterator

from . import expert_router as er
from .h2o_student import LORA_KEYS_DEFAULT, _get, _set

MEMORY_MODES = ("resident", "disk")


class LoraFusionError(Exception):
    """画像 LoRA 融合の検証・状態・推論限定制約に関するエラー。"""


class LoraFusionOptInError(LoraFusionError):
    """明示オプトイン（enabled=True）なしで融合ルートを作ろうとしたエラー。"""


class AdapterVerificationError(LoraFusionError):
    """基盤モデルと LoRA アダプタの照合・形式・形状・有限性検査のエラー。"""


class LoraFusionBrokenError(LoraFusionError):
    """切替や推論の失敗後に元の線形層への完全復元を確認できず、安全のため停止した状態。"""


@dataclass(frozen=True)
class LoraFusionConfig:
    """画像 LoRA 融合の設定。既定は `enabled=False`（明示オプトイン必須）。"""

    enabled: bool = False
    dequantize: bool = False
    memory_mode: str = "resident"
    release_lora_weights: bool = True
    clear_cache_every: int = 8
    cache_limit_bytes: int | None = None
    restore_after_predict: bool = False
    check_finite: bool = True
    verify_base: bool = True

    def __post_init__(self) -> None:
        for flag_name in (
            "enabled",
            "dequantize",
            "release_lora_weights",
            "restore_after_predict",
            "check_finite",
            "verify_base",
        ):
            val = getattr(self, flag_name)
            if not isinstance(val, bool):
                raise ValueError(f"{flag_name} must be bool, got {val!r}")
        if self.memory_mode not in MEMORY_MODES:
            raise ValueError(
                f"memory_mode must be one of {MEMORY_MODES}, got {self.memory_mode!r}"
            )
        if (
            isinstance(self.clear_cache_every, bool)
            or not isinstance(self.clear_cache_every, int)
            or self.clear_cache_every < 0
        ):
            raise ValueError(
                f"clear_cache_every must be int >= 0, got {self.clear_cache_every!r}"
            )
        if self.cache_limit_bytes is not None and (
            isinstance(self.cache_limit_bytes, bool)
            or not isinstance(self.cache_limit_bytes, int)
            or self.cache_limit_bytes <= 0
        ):
            raise ValueError(
                f"cache_limit_bytes must be None or int > 0, got {self.cache_limit_bytes!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _FusionSlot:
    layer_idx: int
    block: Any
    key: str
    base_linear: Any
    fused_linear: Any | None = None
    is_quantized: bool = False
    group_size: int | None = None
    bits: int | None = None
    mode: str = "affine"
    has_bias: bool = False
    fused_nbytes: int = 0


def _resolve_config(
    config: LoraFusionConfig | None,
    enabled: bool | None,
    overrides: dict[str, Any],
) -> LoraFusionConfig:
    base_dict = config.to_dict() if config is not None else LoraFusionConfig().to_dict()
    if enabled is not None:
        base_dict["enabled"] = enabled
    for k, v in overrides.items():
        if v is not None:
            base_dict[k] = v
    return LoraFusionConfig(**base_dict)


def _ensure_inference(student: Any, where: str) -> None:
    model = getattr(student, "model", None)
    if getattr(model, "training", False):
        raise LoraFusionError(
            f"{where}: 推論限定のため model.training=True では実行できません"
        )


def _linear_dims(linear: Any, nn_mod: Any) -> tuple[int, int]:
    out_dims, in_dims = (int(d) for d in linear.weight.shape)
    if isinstance(linear, nn_mod.QuantizedLinear):
        in_dims = in_dims * 32 // int(linear.bits)
    return in_dims, out_dims


def _module_nbytes(mod: Any) -> int:
    total = 0
    for attr in ("weight", "scales", "biases", "bias"):
        arr = getattr(mod, attr, None)
        if arr is not None and hasattr(arr, "nbytes"):
            total += int(arr.nbytes)
    return total


def _assert_arrays_finite(arrays: list[tuple[str, Any]], mx: Any, context: str) -> None:
    checks = []
    names = []
    for name, arr in arrays:
        if arr is None or getattr(arr, "size", 0) == 0:
            continue
        if mx.issubdtype(arr.dtype, mx.floating):
            checks.append(mx.all(mx.isfinite(arr)))
            names.append(name)
    if not checks:
        return
    stacked = mx.stack(checks)
    mx.eval(stacked)
    if not bool(mx.all(stacked).item()):
        bad = [n for n, flag in zip(names, stacked.tolist()) if not flag]
        raise AdapterVerificationError(f"{context} に非有限値 (NaN/Inf) が含まれます: {bad}")


def _verify_adapter_files(
    student: Any,
    adapter_dir: str,
    *,
    verify_base: bool,
) -> tuple[str, str, dict[str, Any], dict[str, Any], str]:
    """ディスク上のアダプタを基盤モデルと照合し、(adapter_path, config_path, cfg, base_id, sha256) を返す。"""
    ad_dir = os.path.abspath(adapter_dir)
    if not os.path.isdir(ad_dir):
        raise AdapterVerificationError(f"adapter_dir がディレクトリではありません: {adapter_dir}")
    apath = os.path.join(ad_dir, er.ADAPTER_FILE)
    cpath = os.path.join(ad_dir, er.CONFIG_FILE)
    try:
        cfg, _ = er.load_adapter_config(cpath)
        if verify_base:
            model_dir = getattr(student, "model_dir", None)
            if not model_dir:
                raise AdapterVerificationError("student.model_dir が未設定のため基盤照合できません")
            base_id = er.base_identity(model_dir)
            er.check_adapter(apath, cfg, base_id)
        else:
            # verify_base=False でも safetensors ヘッダ・テンソル構成・rank・モジュール数は必ず検査する
            base_id = {
                "base_model_dir": cfg.get("base_model_dir"),
                "base_revision": cfg.get("base_revision"),
                "num_layers": len(student.lm.model.layers),
            }
            er.check_adapter(apath, cfg, base_id)
        adapter_sha = er.sha256_file(apath)
    except er.RouterError as exc:
        raise AdapterVerificationError(str(exc)) from exc
    return apath, cpath, cfg, base_id, adapter_sha


def _verify_student_slots_clean(student: Any, nn_mod: Any, LoRALinear: Any) -> None:
    if getattr(student, "lora_config", None) is not None:
        raise AdapterVerificationError(
            "student には既に LoRA が設定されています（adapter_dir を外すか素の H2OStudent を渡してください）"
        )
    blocks = student.lm.model.layers
    for i, block in enumerate(blocks):
        for key in LORA_KEYS_DEFAULT:
            lin = _get(block, key)
            if isinstance(lin, LoRALinear):
                raise AdapterVerificationError(
                    f"student の層 {i}.{key} に既に LoRALinear が適用されています"
                )


def _validate_runtime_lora_config(lc: Any, num_layers: int) -> dict[str, Any]:
    if not isinstance(lc, dict):
        raise AdapterVerificationError("adapter_dir が未指定で、student.lora_config もありません")
    layers = lc.get("layers")
    keys = lc.get("keys")
    n_modules = lc.get("n_modules")
    if (
        not isinstance(layers, list)
        or not layers
        or len(set(layers)) != len(layers)
        or not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < num_layers for i in layers)
    ):
        raise AdapterVerificationError(f"student.lora_config['layers'] が不正です: {layers!r}")
    if (
        not isinstance(keys, list)
        or not keys
        or len(set(keys)) != len(keys)
        or not all(isinstance(k, str) for k in keys)
    ):
        raise AdapterVerificationError(f"student.lora_config['keys'] が不正です: {keys!r}")
    if isinstance(n_modules, bool) or not isinstance(n_modules, int) or n_modules <= 0:
        raise AdapterVerificationError(f"student.lora_config['n_modules'] が不正です: {n_modules!r}")
    return lc


def _collect_specs_from_adapter(
    student: Any,
    adapter_dir: str,
    *,
    verify_base: bool,
    check_finite: bool,
    mx: Any,
    nn: Any,
    LoRALinear: Any,
) -> tuple[list[tuple[int, Any, str, Any, Any, Any, float]], dict[str, Any], dict[str, Any]]:
    _verify_student_slots_clean(student, nn, LoRALinear)
    apath, _cpath, acfg, base_id, sha = _verify_adapter_files(
        student, adapter_dir, verify_base=verify_base
    )
    lc = acfg["lora"]
    blocks = student.lm.model.layers
    weights_dict = mx.load(apath)
    specs: list[tuple[int, Any, str, Any, Any, Any, float]] = []
    expected_keys: set[str] = set()
    for i in lc["layers"]:
        if i >= len(blocks):
            raise AdapterVerificationError(f"層番号 {i} がモデル層数 {len(blocks)} を超えます")
        block = blocks[i]
        for key in lc["keys"]:
            base = _get(block, key)
            if base is None:
                continue
            if not isinstance(base, (nn.Linear, nn.QuantizedLinear)):
                raise AdapterVerificationError(
                    f"層 {i}.{key} は線形層ではありません: {type(base).__name__}"
                )
            pfx = f"language_model.model.layers.{i}.{key}."
            ka, kb = pfx + "lora_a", pfx + "lora_b"
            a, b = weights_dict.get(ka), weights_dict.get(kb)
            if a is None or b is None:
                raise AdapterVerificationError(f"LoRA 重みが不足しています: {pfx}")
            in_dims, out_dims = _linear_dims(base, nn)
            if tuple(a.shape) != (in_dims, lc["rank"]) or tuple(b.shape) != (lc["rank"], out_dims):
                raise AdapterVerificationError(
                    f"LoRA 形状が基盤と不一致です: {pfx} a={tuple(a.shape)} b={tuple(b.shape)} base=({in_dims}, {out_dims})"
                )
            if check_finite:
                _assert_arrays_finite([(ka, a), (kb, b)], mx, pfx)
            expected_keys.update((ka, kb))
            specs.append((i, block, key, base, a, b, float(lc["scale"])))
    if len(specs) != lc["n_modules"] or set(weights_dict) != expected_keys:
        raise AdapterVerificationError(
            f"LoRA モジュール数が不一致です: {len(specs)} != {lc['n_modules']}"
        )
    meta = {
        "adapter_dir": os.path.abspath(adapter_dir),
        "adapter_sha256": sha,
        "base_identity": base_id,
        "lora_config": dict(lc),
    }
    return specs, weights_dict, meta


def _collect_specs_from_student(
    student: Any,
    *,
    check_finite: bool,
    mx: Any,
    nn: Any,
    LoRALinear: Any,
) -> tuple[list[tuple[int, Any, str, Any, Any]], dict[str, Any]]:
    blocks = student.lm.model.layers
    lc = _validate_runtime_lora_config(getattr(student, "lora_config", None), len(blocks))
    specs: list[tuple[int, Any, str, Any, Any]] = []
    for i in lc["layers"]:
        block = blocks[i]
        for key in lc["keys"]:
            lin = _get(block, key)
            if isinstance(lin, LoRALinear):
                if not isinstance(lin.linear, (nn.Linear, nn.QuantizedLinear)):
                    raise AdapterVerificationError(
                        f"層 {i}.{key} の base linear が不正です: {type(lin.linear).__name__}"
                    )
                if check_finite:
                    _assert_arrays_finite(
                        [
                            (f"layers.{i}.{key}.lora_a", lin.lora_a),
                            (f"layers.{i}.{key}.lora_b", lin.lora_b),
                        ],
                        mx,
                        f"layers.{i}.{key}",
                    )
                specs.append((i, block, key, lin.linear, lin))
    if not specs or len(specs) != lc["n_modules"]:
        raise AdapterVerificationError(
            f"LoRALinear モジュール数が lora_config と一致しません: {len(specs)} != {lc['n_modules']}"
        )
    return specs, {"lora_config": dict(lc)}


def _fuse_linear_weights(
    base_linear: Any,
    lora_a: Any,
    lora_b: Any,
    scale: float,
    *,
    dequantize: bool,
    mx: Any,
    nn_mod: Any,
) -> Any:
    """元の線形層を一切変更せず、LoRALinear.fuse(dequantize=...) と同一の式で新しい線形層を作る。"""
    has_bias = "bias" in base_linear
    is_quantized = isinstance(base_linear, nn_mod.QuantizedLinear)
    if is_quantized:
        weight = mx.dequantize(
            base_linear.weight,
            base_linear.scales,
            getattr(base_linear, "biases", None),
            group_size=base_linear.group_size,
            bits=base_linear.bits,
            mode=base_linear.mode,
        )
    else:
        weight = base_linear.weight

    delta = ((float(scale) * lora_b.T) @ lora_a.T).astype(weight.dtype)
    fused_weight = weight + delta
    output_dims, input_dims = (int(d) for d in fused_weight.shape)
    fused = nn_mod.Linear(input_dims, output_dims, bias=has_bias)
    fused.weight = fused_weight
    if has_bias:
        fused.bias = base_linear.bias

    if is_quantized and not dequantize:
        fused = nn_mod.QuantizedLinear.from_linear(
            fused,
            base_linear.group_size,
            base_linear.bits,
            mode=base_linear.mode,
        )

    fused.freeze()
    fused.eval()
    return fused


def _extract_module_tensors(mod: Any) -> dict[str, Any]:
    out = {"weight": mod.weight}
    for attr in ("scales", "biases", "bias"):
        val = getattr(mod, attr, None)
        if val is not None:
            out[attr] = val
    return out


def _rebuild_fused_module(slot: _FusionSlot, tensors: dict[str, Any], nn_mod: Any) -> Any:
    w = tensors["weight"]
    if slot.is_quantized:
        out_dims = int(w.shape[0])
        in_dims = int(w.shape[1]) * 32 // int(slot.bits)
        mod = nn_mod.QuantizedLinear(
            in_dims,
            out_dims,
            bias=slot.has_bias,
            group_size=slot.group_size,
            bits=slot.bits,
            mode=slot.mode,
        )
        mod.weight = w
        mod.scales = tensors["scales"]
        mod.biases = tensors.get("biases")
    else:
        out_dims, in_dims = (int(d) for d in w.shape)
        mod = nn_mod.Linear(in_dims, out_dims, bias=slot.has_bias)
        mod.weight = w
    if slot.has_bias:
        mod.bias = slot.base_linear.bias
    mod.freeze()
    mod.eval()
    return mod


def _safe_clear_labels(student: Any) -> None:
    labels = getattr(student, "_labels", None)
    if isinstance(labels, dict):
        labels.clear()


class _BaseImageRoute:
    """単一所有者・ロック保護つきの画像/文字切替推論ラッパの共通基盤。"""

    is_fused: bool = False

    def __init__(self, student: Any):
        self._student = student
        self._lock = threading.RLock()
        self._slots: list[_FusionSlot] = []
        self._mode = "base"
        self._closed = False
        self._broken: str | None = None
        self.metadata: dict[str, Any] = {}
        self.stats: dict[str, Any] = {
            "image_requests": 0,
            "text_requests": 0,
            "switches_to_image": 0,
            "switches_to_base": 0,
            "exception_restores": 0,
            "clear_cache_calls": 0,
        }

    def _ensure_ready_locked(self) -> None:
        if self._broken is not None:
            raise LoraFusionBrokenError(self._broken)
        if self._closed:
            raise LoraFusionError("Route is already closed")
        if getattr(getattr(self._student, "model", None), "training", False):
            self._safe_restore_base_locked()
            raise LoraFusionError("推論限定のため model.training=True では実行できません")

    def is_base(self) -> bool:
        with self._lock:
            return all(_get(s.block, s.key) is s.base_linear for s in self._slots)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "is_fused": self.is_fused,
                "mode": self._mode,
                "is_base": self.is_base(),
                "closed": self._closed,
                "broken": self._broken,
                "metadata": dict(self.metadata),
                "stats": dict(self.stats),
            }

    def _apply_base_locked(self) -> None:
        for s in self._slots:
            _set(s.block, s.key, s.base_linear)
        if not all(_get(s.block, s.key) is s.base_linear for s in self._slots):
            raise RuntimeError("元の線形層への完全復元を検証できませんでした")
        _safe_clear_labels(self._student)
        self._on_base_restored_locked()
        self._mode = "base"

    def _on_base_restored_locked(self) -> None:
        pass

    def _apply_image_locked(self) -> None:
        raise NotImplementedError

    def _safe_restore_base_locked(self) -> None:
        try:
            self._apply_base_locked()
        except Exception as exc:  # noqa: BLE001
            self._broken = f"元の線形層への復元に失敗しました: {exc!r}"
            raise LoraFusionBrokenError(self._broken) from exc

    def _switch_locked(self, target_mode: str) -> None:
        if target_mode == "base" and self._mode == "base" and all(
            _get(s.block, s.key) is s.base_linear for s in self._slots
        ):
            return
        if target_mode == "image" and self._mode == "image":
            return
        try:
            self._mode = "<switching>"
            if target_mode == "base":
                self._apply_base_locked()
                self.stats["switches_to_base"] += 1
            elif target_mode == "image":
                self._apply_image_locked()
                self._mode = "image"
                self.stats["switches_to_image"] += 1
            else:
                raise ValueError(f"Unknown target mode: {target_mode!r}")
        except BaseException as exc:
            try:
                self._apply_base_locked()
            except BaseException as rollback_exc:
                self._broken = f"切替失敗後の復元に失敗しました: {exc!r} / {rollback_exc!r}"
                raise LoraFusionBrokenError(self._broken) from exc
            self.stats["exception_restores"] += 1
            raise

    def prepare(self, row: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._ensure_ready_locked()
            return self._student.prepare(row)

    def predict(self, prep: dict[str, Any], use_vision_cache: bool = False) -> Any:
        with self._lock:
            self._ensure_ready_locked()
            want_image = prep.get("pixel_values") is not None
            target = "image" if want_image else "base"
            self._switch_locked(target)
            if want_image:
                self.stats["image_requests"] += 1
            else:
                self.stats["text_requests"] += 1
            try:
                out = self._student.predict(prep, use_vision_cache=use_vision_cache)
            except BaseException:
                self.stats["exception_restores"] += 1
                self._safe_restore_base_locked()
                raise
            if want_image and self._should_restore_after_predict():
                self._safe_restore_base_locked()
            return out

    def _should_restore_after_predict(self) -> bool:
        return False

    def restore(self) -> None:
        with self._lock:
            if self._broken is not None:
                raise LoraFusionBrokenError(self._broken)
            self._safe_restore_base_locked()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                if self._broken is None:
                    self._safe_restore_base_locked()
            finally:
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


class UnfusedImageRoute(_BaseImageRoute):
    """未融合の画像限定 LoRA ルート（明示オプトイン前の既定 / A-B 比較の基準側）。"""

    is_fused: bool = False

    def __init__(
        self,
        student: Any,
        adapter_dir: str | None = None,
        *,
        verify_base: bool = True,
        check_finite: bool = True,
        restore_after_predict: bool = False,
    ):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.trainer.peft import LoRALinear

        _ensure_inference(student, "UnfusedImageRoute")
        super().__init__(student)
        self._mx = mx
        self._restore_after_predict = bool(restore_after_predict)
        self.metadata = {"fused": False}

        if adapter_dir is not None:
            specs, _weights, meta = _collect_specs_from_adapter(
                student,
                adapter_dir,
                verify_base=verify_base,
                check_finite=check_finite,
                mx=mx,
                nn=nn,
                LoRALinear=LoRALinear,
            )
            lc = meta["lora_config"]
            slots: list[_FusionSlot] = []
            lora_modules: list[Any] = []
            for i, block, key, base, a, b, scale in specs:
                m = LoRALinear.from_base(base, r=lc["rank"], dropout=0.0, scale=scale)
                m.lora_a, m.lora_b = a, b
                m.eval()
                mx.eval(m.lora_a, m.lora_b)
                slots.append(_FusionSlot(layer_idx=i, block=block, key=key, base_linear=base, fused_linear=m))
                lora_modules.append(m)
            self._slots = slots
            self._lora_modules = lora_modules
            self.metadata.update(meta, n_modules=len(slots))
        else:
            specs_student, meta = _collect_specs_from_student(
                student, check_finite=check_finite, mx=mx, nn=nn, LoRALinear=LoRALinear
            )
            slots = []
            for i, block, key, base, lin in specs_student:
                lin.eval()
                slots.append(_FusionSlot(layer_idx=i, block=block, key=key, base_linear=base, fused_linear=lin))
            self._slots = slots
            self._lora_modules = [s.fused_linear for s in slots]
            self.metadata.update(meta, n_modules=len(slots))
        self._apply_base_locked()

    def _apply_image_locked(self) -> None:
        for s in self._slots:
            _set(s.block, s.key, s.fused_linear)
        _safe_clear_labels(self._student)

    def _should_restore_after_predict(self) -> bool:
        return self._restore_after_predict

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                super().close()
            finally:
                self._lora_modules = []
                for s in self._slots:
                    s.fused_linear = None
                gc.collect()
                self._mx.clear_cache()
                self.stats["clear_cache_calls"] += 1


class FusedImageRoute(_BaseImageRoute):
    """H2OStudent 向け推論限定・明示オプトインの画像 LoRA 融合ラッパ。

    - 画像要求（`pixel_values is not None`）のみ 8bit 再量子化済みの融合線形層を使う。
    - 文字要求（`pixel_values is None`）では元の未改変線形層インスタンスへ完全復元する。
    - 融合中・切替中・推論中の例外発生時は全層を元の線形層へ復元する。
    """

    is_fused: bool = True

    def __init__(
        self,
        student: Any,
        adapter_dir: str | None = None,
        *,
        config: LoraFusionConfig | None = None,
        enabled: bool | None = None,
        dequantize: bool | None = None,
        memory_mode: str | None = None,
        release_lora_weights: bool | None = None,
        clear_cache_every: int | None = None,
        cache_limit_bytes: int | None = None,
        restore_after_predict: bool | None = None,
        check_finite: bool | None = None,
        verify_base: bool | None = None,
    ):
        cfg = _resolve_config(
            config,
            enabled,
            {
                "dequantize": dequantize,
                "memory_mode": memory_mode,
                "release_lora_weights": release_lora_weights,
                "clear_cache_every": clear_cache_every,
                "cache_limit_bytes": cache_limit_bytes,
                "restore_after_predict": restore_after_predict,
                "check_finite": check_finite,
                "verify_base": verify_base,
            },
        )
        if not cfg.enabled:
            raise LoraFusionOptInError(
                "画像 LoRA 融合は 8bit 再量子化の精度差を伴うため明示オプトインが必要です "
                "(enabled=True または LoraFusionConfig(enabled=True) を指定してください)"
            )
        _ensure_inference(student, "FusedImageRoute")

        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.trainer.peft import LoRALinear

        super().__init__(student)
        self.config = cfg
        self._mx = mx
        self._nn = nn
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._layer_files: dict[int, str] = {}
        self._prev_cache_limit: int | None = None
        self.metadata = {
            "fused": True,
            "dequantize": cfg.dequantize,
            "memory_mode": cfg.memory_mode,
            "requantization_expected": not cfg.dequantize,
            "n_modules": 0,
            "n_quantized_modules": 0,
            "fused_bytes": 0,
            "released_lora_bytes": 0,
        }

        if cfg.cache_limit_bytes is not None:
            self._prev_cache_limit = int(mx.set_cache_limit(cfg.cache_limit_bytes))

        try:
            self._build_fused_slots(student, adapter_dir, cfg, mx, nn, LoRALinear)
        except BaseException:
            self._cleanup_on_init_failure()
            raise

    def _cleanup_on_init_failure(self) -> None:
        try:
            if self._slots:
                for s in self._slots:
                    _set(s.block, s.key, s.base_linear)
                    s.fused_linear = None
        finally:
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None
            if self._prev_cache_limit is not None:
                self._mx.set_cache_limit(self._prev_cache_limit)
                self._prev_cache_limit = None
            gc.collect()
            self._mx.clear_cache()

    def _build_fused_slots(
        self,
        student: Any,
        adapter_dir: str | None,
        cfg: LoraFusionConfig,
        mx: Any,
        nn: Any,
        LoRALinear: Any,
    ) -> None:
        t0 = time.perf_counter()
        weights_dict: dict[str, Any] | None = None
        released_bytes = 0

        if adapter_dir is not None:
            slots_spec, weights_dict, meta = _collect_specs_from_adapter(
                student,
                adapter_dir,
                verify_base=cfg.verify_base,
                check_finite=cfg.check_finite,
                mx=mx,
                nn=nn,
                LoRALinear=LoRALinear,
            )
            self.metadata.update(meta)
        else:
            specs_student, meta = _collect_specs_from_student(
                student, check_finite=cfg.check_finite, mx=mx, nn=nn, LoRALinear=LoRALinear
            )
            slots_spec = [
                (i, block, key, base, lin.lora_a, lin.lora_b, float(lin.scale))
                for i, block, key, base, lin in specs_student
            ]
            self.metadata.update(meta)

        if cfg.memory_mode == "disk":
            self._temp_dir = tempfile.TemporaryDirectory(prefix="jev_lora_fusion_")

        built_slots: list[_FusionSlot] = []
        disk_layer_buffers: dict[int, dict[str, Any]] = {}
        n_quantized = 0
        fused_bytes = 0

        for idx, (layer_idx, block, key, base_linear, lora_a, lora_b, scale) in enumerate(slots_spec):
            is_q = isinstance(base_linear, nn.QuantizedLinear)
            fused_mod = _fuse_linear_weights(
                base_linear,
                lora_a,
                lora_b,
                scale,
                dequantize=cfg.dequantize,
                mx=mx,
                nn_mod=nn,
            )
            tensors = _extract_module_tensors(fused_mod)
            mx.eval(*tensors.values())
            if cfg.check_finite:
                _assert_arrays_finite(
                    [(f"fused.{layer_idx}.{key}.{k}", v) for k, v in tensors.items()],
                    mx,
                    f"fused layers.{layer_idx}.{key}",
                )
            mod_bytes = _module_nbytes(fused_mod)
            fused_bytes += mod_bytes
            if isinstance(fused_mod, nn.QuantizedLinear):
                n_quantized += 1

            slot = _FusionSlot(
                layer_idx=layer_idx,
                block=block,
                key=key,
                base_linear=base_linear,
                fused_linear=fused_mod if cfg.memory_mode == "resident" else None,
                is_quantized=isinstance(fused_mod, nn.QuantizedLinear),
                group_size=getattr(base_linear, "group_size", None) if is_q else None,
                bits=getattr(base_linear, "bits", None) if is_q else None,
                mode=getattr(base_linear, "mode", "affine") if is_q else "affine",
                has_bias="bias" in base_linear,
                fused_nbytes=mod_bytes,
            )
            built_slots.append(slot)

            if cfg.memory_mode == "disk":
                buf = disk_layer_buffers.setdefault(layer_idx, {})
                for tname, tval in tensors.items():
                    if tname != "bias":
                        buf[f"{key}.{tname}"] = tval
                del fused_mod
                # 同じ層の全モジュールが揃ったらすぐ書き出して解放（ピーク追加メモリを 1 層分に抑える）
                next_layer = slots_spec[idx + 1][0] if idx + 1 < len(slots_spec) else None
                if next_layer != layer_idx:
                    assert self._temp_dir is not None
                    lpath = os.path.join(self._temp_dir.name, f"layer_{layer_idx}.safetensors")
                    mx.save_safetensors(lpath, buf)
                    self._layer_files[layer_idx] = lpath
                    disk_layer_buffers.pop(layer_idx, None)
                    mx.clear_cache()
                    self.stats["clear_cache_calls"] += 1

            if cfg.release_lora_weights:
                released_bytes += int(lora_a.nbytes) + int(lora_b.nbytes)
                if weights_dict is not None:
                    pfx = f"language_model.model.layers.{layer_idx}.{key}."
                    weights_dict.pop(pfx + "lora_a", None)
                    weights_dict.pop(pfx + "lora_b", None)

            if cfg.clear_cache_every > 0 and (idx + 1) % cfg.clear_cache_every == 0:
                mx.clear_cache()
                self.stats["clear_cache_calls"] += 1

        del slots_spec
        if weights_dict is not None:
            weights_dict.clear()

        # すべて成功してから初めて student のスロットを base に確定する（Path B でも LoRALinear を外す）
        self._slots = built_slots
        for s in self._slots:
            _set(s.block, s.key, s.base_linear)
        if adapter_dir is None and cfg.release_lora_weights:
            student.lora_config = None
        _safe_clear_labels(student)

        gc.collect()
        mx.clear_cache()
        self.stats["clear_cache_calls"] += 1
        self._mode = "base"

        self.metadata.update(
            n_modules=len(self._slots),
            n_quantized_modules=n_quantized,
            fused_bytes=fused_bytes,
            released_lora_bytes=released_bytes,
            fusion_seconds=time.perf_counter() - t0,
        )

    def _on_base_restored_locked(self) -> None:
        if self.config.memory_mode == "disk":
            dropped = False
            for s in self._slots:
                if s.fused_linear is not None:
                    s.fused_linear = None
                    dropped = True
            if dropped:
                gc.collect()
                self._mx.clear_cache()
                self.stats["clear_cache_calls"] += 1

    def _apply_image_locked(self) -> None:
        if self.config.memory_mode == "disk":
            loaded_by_layer: dict[int, dict[str, Any]] = {}
            try:
                for layer_idx, lpath in self._layer_files.items():
                    loaded_by_layer[layer_idx] = self._mx.load(lpath)
                for s in self._slots:
                    raw = loaded_by_layer[s.layer_idx]
                    tensors = {
                        tname: raw[f"{s.key}.{tname}"]
                        for tname in ("weight", "scales", "biases")
                        if f"{s.key}.{tname}" in raw
                    }
                    s.fused_linear = _rebuild_fused_module(s, tensors, self._nn)
            finally:
                loaded_by_layer.clear()
        for s in self._slots:
            if s.fused_linear is None:
                raise LoraFusionError(f"融合済みモジュールが未構築です: layers.{s.layer_idx}.{s.key}")
            _set(s.block, s.key, s.fused_linear)
        _safe_clear_labels(self._student)

    def _should_restore_after_predict(self) -> bool:
        return self.config.restore_after_predict

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                super().close()
            finally:
                for s in self._slots:
                    s.fused_linear = None
                if self._temp_dir is not None:
                    self._temp_dir.cleanup()
                    self._temp_dir = None
                self._layer_files.clear()
                if self._prev_cache_limit is not None:
                    self._mx.set_cache_limit(self._prev_cache_limit)
                    self._prev_cache_limit = None
                gc.collect()
                self._mx.clear_cache()
                self.stats["clear_cache_calls"] += 1


def build_image_route(
    student: Any,
    adapter_dir: str | None = None,
    *,
    fuse: bool | None = None,
    config: LoraFusionConfig | None = None,
    **kwargs: Any,
) -> UnfusedImageRoute | FusedImageRoute:
    """画像限定 LoRA ルートを構築する（既定は未融合。fuse=True または config.enabled=True で融合）。"""
    cfg = _resolve_config(config, fuse, kwargs)
    if not cfg.enabled:
        return UnfusedImageRoute(
            student,
            adapter_dir,
            verify_base=cfg.verify_base,
            check_finite=cfg.check_finite,
            restore_after_predict=cfg.restore_after_predict,
        )
    return FusedImageRoute(student, adapter_dir, config=cfg)


@contextmanager
def lora_fusion_context(
    student: Any,
    adapter_dir: str | None = None,
    *,
    enabled: bool = False,
    config: LoraFusionConfig | None = None,
    **kwargs: Any,
) -> Iterator[UnfusedImageRoute | FusedImageRoute]:
    """コンテキスト内でのみ画像 LoRA（既定は未融合、enabled=True で融合）を使い、終了時に復元・解放する。"""
    route = build_image_route(student, adapter_dir, fuse=enabled, config=config, **kwargs)
    try:
        yield route
    finally:
        route.close()
