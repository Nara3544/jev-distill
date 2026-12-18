"""H2O-Lightning-4B (Qwen3.5 Gated DeltaNet) 学習時 A-1 高速化（明示オプトイン・可逆）。

調査結果の要点:
- ``H2OStudent`` が ``model.train()`` で学習するとき、言語側 32 層のうち 24 層の線形注意
  (``Qwen3_5GatedDeltaNet.__call__`` in ``mlx_vlm/models/qwen3_5/language.py``) は
  ``use_kernel=not self.training``（= ``False``）で
  ``mlx_vlm.models.qwen3_5.gated_delta.gated_delta_update`` を呼ぶ。
- ``T > 1`` かつスカラーゲート (``g.ndim == 3``) のとき ``gated_delta_chunked`` が選択され、
  チャンク長 ``C=64`` ごとに ``_invert_unit_lower(mx.eye(C, dtype=mx.float32) + A, C)``
  を呼び出す（元実装は 63 段の逐次前進代入ループ）。
- ``_invert_unit_lower(Tmat, C)`` の契約:
  1. 引数: ``Tmat`` (shape ``[..., C, C]``), ``C: int``。
  2. 符号: 呼び出し元は ``I + A``（正符号）を渡す。元実装は対角を 1・上三角を 0 とみなし、
     狭義下三角 ``tril(Tmat, -1)`` のみから ``(I + tril(Tmat, -1))^{-1}`` を計算する。
  3. dtype: 順伝播出力は ``float64`` 入力時のみ ``float64``、それ以外（``bf16``/``fp16``/``fp32``）は
     ``float32``。自動微分の入力勾配は ``Tmat.dtype`` と一致する。

本モジュールは import だけでは既存経路を一切変更しない。``enable_fast_delta()`` または
``fast_delta_context()`` による明示オプトインでのみ ``_invert_unit_lower`` を
再帰的 2x2 ブロック分割（および任意の解析的 custom VJP）へ差し替え、``disable_fast_delta()``
またはコンテキスト終了で元の関数へ完全に復元できる。
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import sys
import threading
from typing import Any, Callable, Iterator

import mlx.core as mx

TARGET_MODULE = "mlx_vlm.models.qwen3_5.gated_delta"
TARGET_ATTR = "_invert_unit_lower"
_MODE_ATTR = "_jevdistill_delta_fast_mode"

_LOCK = threading.RLock()
_ORIG_INVERT: Callable[[mx.array, int], mx.array] | None = None


def _work_dtype(dtype: mx.Dtype) -> mx.Dtype:
    return mx.float64 if dtype == mx.float64 else mx.float32


def _validate_unit_lower_args(Tmat: mx.array, C: int | None) -> int:
    if Tmat.ndim < 2:
        raise ValueError(f"Tmat must be at least 2D, got shape {tuple(Tmat.shape)}")
    rows, cols = int(Tmat.shape[-2]), int(Tmat.shape[-1])
    if rows != cols:
        raise ValueError(f"Tmat last two dims must be square, got {tuple(Tmat.shape)}")
    if C is not None:
        if isinstance(C, bool) or not isinstance(C, int):
            try:
                c_int = int(C)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"C must be an integer, got {C!r}") from exc
            if isinstance(C, bool):
                raise ValueError(f"C must be an integer, got {C!r}")
        else:
            c_int = C
        if c_int < 0:
            raise ValueError(f"C must be non-negative, got {c_int}")
        if c_int != cols:
            raise ValueError(f"C ({c_int}) does not match Tmat.shape[-1] ({cols})")
        return c_int
    return cols


def invert_unit_lower_block(Tmat: mx.array, C: int | None = None) -> mx.array:
    """再帰的 2x2 ブロック分割で単位下三角行列 ``(I + tril(Tmat, -1))^{-1}`` を計算する。

    元実装 ``_invert_unit_lower`` の 63 段逐次ループを深さ ``ceil(log2(C))`` 段
    （``C=64`` で 6 段）の並列ブロック消去へ置き換える。
    ``L = I + tril(Tmat, -1)`` に対し、各段で下三角ブロックを分割して
    ``[[L11, 0], [L21, L22]]^{-1} = [[L11^{-1}, 0], [-L22^{-1} L21 L11^{-1}, L22^{-1}]]``
    をボトムアップに統合するため、Neumann 級数と異なり直接消去として厳密かつ数値的に安定。
    """
    c = _validate_unit_lower_args(Tmat, C)
    work_dtype = _work_dtype(Tmat.dtype)
    batch_shape = tuple(int(d) for d in Tmat.shape[:-2])

    if c == 0:
        return mx.zeros(batch_shape + (0, 0), dtype=work_dtype)
    if c == 1:
        return mx.ones(batch_shape + (1, 1), dtype=work_dtype)

    L = Tmat.astype(work_dtype)
    P = 1 << (c - 1).bit_length()
    if P != c:
        pad_n = P - c
        zero_scalar = mx.zeros((), dtype=work_dtype)
        z_right = mx.broadcast_to(zero_scalar, batch_shape + (c, pad_n))
        z_bot_left = mx.broadcast_to(zero_scalar, batch_shape + (pad_n, c))
        eye_br = mx.broadcast_to(
            mx.eye(pad_n, dtype=work_dtype), batch_shape + (pad_n, pad_n)
        )
        top = mx.concatenate([L, z_right], axis=-1)
        bot = mx.concatenate([z_bot_left, eye_br], axis=-1)
        L = mx.concatenate([top, bot], axis=-2)

    # Stage 0 (s=1 -> 2x2): 狭義下三角の -1 対角成分のみを読み、対角・上三角は無視する
    a21 = mx.diagonal(L, offset=-1, axis1=-2, axis2=-1)[..., ::2][..., None, None]
    ones = mx.ones_like(a21)
    zeros = mx.zeros_like(a21)
    inv = mx.concatenate(
        [
            mx.concatenate([ones, zeros], axis=-1),
            mx.concatenate([-a21, ones], axis=-1),
        ],
        axis=-2,
    )

    s = 2
    zero_scalar = mx.zeros((), dtype=work_dtype)
    while s < P:
        n = P // (2 * s)
        L_sub = L.reshape(batch_shape + (n, 2, s, n, 2, s))[..., :, 1, :, :, 0, :]
        L21 = mx.moveaxis(mx.diagonal(L_sub, offset=0, axis1=-4, axis2=-2), -1, -3)

        inv_pair = inv.reshape(batch_shape + (n, 2, s, s))
        inv11 = inv_pair[..., 0, :, :]
        inv22 = inv_pair[..., 1, :, :]
        off = -(inv22 @ (L21 @ inv11))
        z = mx.broadcast_to(zero_scalar, inv11.shape)
        inv = mx.concatenate(
            [
                mx.concatenate([inv11, z], axis=-1),
                mx.concatenate([off, inv22], axis=-1),
            ],
            axis=-2,
        )
        s *= 2

    inv = inv[..., 0, :, :]
    if P != c:
        inv = inv[..., :c, :c]
    return inv


@mx.custom_function
def _invert_unit_lower_custom_vjp(Tmat: mx.array) -> mx.array:
    return invert_unit_lower_block(Tmat, int(Tmat.shape[-1]))


@_invert_unit_lower_custom_vjp.vjp
def _invert_unit_lower_vjp(
    primals: mx.array, cotangent: mx.array, output: mx.array
) -> mx.array:
    # Y = (I + tril(Tmat, -1))^{-1} に対し、
    # d(Y)/dL を通じた解析的 VJP は dL = tril(-(Y^T @ cotangent @ Y^T), -1)。
    c = int(output.shape[-1])
    if c <= 1:
        return mx.zeros_like(primals)
    work_dtype = output.dtype
    G = cotangent.astype(work_dtype)
    Yt = mx.swapaxes(output, -1, -2)
    dL = -(Yt @ (G @ Yt))
    return mx.tril(dL, -1).astype(primals.dtype)


def invert_unit_lower_fast(
    Tmat: mx.array, C: int | None = None, *, use_custom_vjp: bool = True
) -> mx.array:
    """ブロック分割版 ``_invert_unit_lower`` の公開エントリ。

    Args:
        Tmat: 形状 ``[..., C, C]`` の行列。狭義下三角のみが使われる。
        C: 行列サイズ（省略時は ``Tmat.shape[-1]``）。指定時は ``Tmat.shape[-1]`` と一致必須。
        use_custom_vjp: ``True`` で解析的 VJP ``tril(-Y^T G Y^T, -1)`` を使用、
            ``False`` でブロック分割順伝播に対する MLX 自動微分を使用。
    """
    c = _validate_unit_lower_args(Tmat, C)
    if use_custom_vjp:
        return _invert_unit_lower_custom_vjp(Tmat)
    return invert_unit_lower_block(Tmat, c)


def _patched_invert_custom_vjp(Tmat: mx.array, C: int) -> mx.array:
    c = _validate_unit_lower_args(Tmat, C)
    if c == 0:
        return invert_unit_lower_block(Tmat, 0)
    return _invert_unit_lower_custom_vjp(Tmat)


def _patched_invert_autograd(Tmat: mx.array, C: int) -> mx.array:
    return invert_unit_lower_block(Tmat, C)


setattr(_patched_invert_custom_vjp, _MODE_ATTR, "block_custom_vjp")
setattr(_patched_invert_autograd, _MODE_ATTR, "block_autograd")


def _get_loaded_target_module():
    return sys.modules.get(TARGET_MODULE)


def is_fast_delta_enabled() -> bool:
    """現在 ``mlx_vlm.models.qwen3_5.gated_delta._invert_unit_lower`` が差し替え済みか返す。"""
    mod = _get_loaded_target_module()
    if mod is None:
        return False
    cur = getattr(mod, TARGET_ATTR, None)
    return bool(cur is not None and getattr(cur, _MODE_ATTR, None) is not None)


def get_fast_delta_status() -> dict[str, Any]:
    """現在のパッチ適用状態を辞書で返す（未ロード時は副作用なく確認する）。"""
    with _LOCK:
        mod = _get_loaded_target_module()
        if mod is None:
            return {
                "enabled": False,
                "mode": None,
                "target": f"{TARGET_MODULE}.{TARGET_ATTR}",
                "module_loaded": False,
                "original_saved": _ORIG_INVERT is not None,
            }
        cur = getattr(mod, TARGET_ATTR, None)
        mode = getattr(cur, _MODE_ATTR, None)
        return {
            "enabled": mode is not None,
            "mode": mode,
            "target": f"{TARGET_MODULE}.{TARGET_ATTR}",
            "module_loaded": True,
            "original_saved": _ORIG_INVERT is not None,
        }


def enable_fast_delta(*, use_custom_vjp: bool = True) -> dict[str, Any]:
    """明示オプトインで Qwen3.5 Gated DeltaNet の ``_invert_unit_lower`` を高速版へ切り替える。"""
    global _ORIG_INVERT
    with _LOCK:
        mod = importlib.import_module(TARGET_MODULE)
        cur = getattr(mod, TARGET_ATTR)
        if getattr(cur, _MODE_ATTR, None) is None and _ORIG_INVERT is None:
            _ORIG_INVERT = cur
        replacement = (
            _patched_invert_custom_vjp if use_custom_vjp else _patched_invert_autograd
        )
        setattr(mod, TARGET_ATTR, replacement)
        return get_fast_delta_status()


def disable_fast_delta() -> bool:
    """差し替えた ``_invert_unit_lower`` を元の実装へ戻す。復元したら ``True``。"""
    with _LOCK:
        mod = _get_loaded_target_module()
        if mod is None or _ORIG_INVERT is None:
            return False
        cur = getattr(mod, TARGET_ATTR, None)
        if getattr(cur, _MODE_ATTR, None) is None:
            return False
        setattr(mod, TARGET_ATTR, _ORIG_INVERT)
        return True


@contextmanager
def fast_delta_context(
    *, enabled: bool = True, use_custom_vjp: bool = True
) -> Iterator[dict[str, Any]]:
    """コンテキスト内でのみ A-1 の有効/無効を切り替え、終了時に直前の状態へ必ず戻す。"""
    with _LOCK:
        mod = importlib.import_module(TARGET_MODULE)
        prev_fn = getattr(mod, TARGET_ATTR)
        if enabled:
            enable_fast_delta(use_custom_vjp=use_custom_vjp)
        else:
            disable_fast_delta()
        status = get_fast_delta_status()
    try:
        yield status
    finally:
        with _LOCK:
            mod = importlib.import_module(TARGET_MODULE)
            setattr(mod, TARGET_ATTR, prev_fn)


def inspect_model_delta_path(target: Any) -> dict[str, Any]:
    """``H2OStudent`` / ``Model`` / ``LanguageModel`` / ``Qwen3_5Model`` の GatedDelta 経路を診断する（読取専用）。"""
    root_model = getattr(target, "model", target)
    lm = getattr(target, "lm", None)
    if lm is None:
        lm = getattr(target, "language_model", target)
    lm_inner = getattr(lm, "model", lm)
    layers = getattr(lm_inner, "layers", None)
    if layers is None:
        layers = getattr(target, "layers", ())
    layers = list(layers) if layers is not None else []

    linear_layers = 0
    full_attn_layers = 0
    uses_qwen3_5_gd = False
    for blk in layers:
        if getattr(blk, "is_linear", False):
            linear_layers += 1
            la = getattr(blk, "linear_attn", None)
            if la is not None:
                mod_name = getattr(la.__class__, "__module__", "")
                if "qwen3_5" in mod_name:
                    uses_qwen3_5_gd = True
        else:
            full_attn_layers += 1

    training = getattr(root_model, "training", None)
    if training is None:
        training = getattr(lm, "training", None)

    status = get_fast_delta_status()
    if training is True:
        expected_path = (
            "use_kernel=False -> gated_delta_chunked -> _invert_unit_lower"
            if uses_qwen3_5_gd
            else "training (non-qwen3_5 linear_attn)"
        )
    elif training is False:
        expected_path = "use_kernel=True -> gated_delta_kernel (eval, _invert_unit_lower unused)"
    else:
        expected_path = "unknown"

    return {
        "total_layers": len(layers),
        "linear_layers": linear_layers,
        "full_attn_layers": full_attn_layers,
        "training": training,
        "uses_qwen3_5_gated_delta": uses_qwen3_5_gd,
        "fast_delta_enabled": status["enabled"],
        "fast_delta_mode": status["mode"],
        "target": status["target"],
        "expected_training_path": expected_path,
    }
