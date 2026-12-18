"""A-2 短文マイクロバッチ化（明示オプトイン。既定は無効で旧挙動・再開互換を保つ）。

1 ステップ内で選ばれた短い文字問（画像なし、n_tokens <= max_tokens）だけを
右パディングでまとめて前向き・逆伝播し、各行の実末尾（L_i - 1）から
選択肢ラベル logits を取り出して行ごとの温度・重みで損失を足し合わせる。

- ステップ内で合計勾配 (grad_accum 問の勾配和) を計算し、最後に n で割るため、
  教師・replay 重みと勾配正規化は逐次実行と数学的に等価になる。
- 画像の問い・長文（n_tokens > max_tokens）・単体しか組めない行は従来通り 1 件ずつ処理する。
- 純 Python の設定・パッキング部は MLX をトップレベル import せず、軽量にテストできる。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class TextBatchConfig:
    """短文マイクロバッチ化の設定。batch_size <= 1 または max_tokens == 0 で無効（既定）。"""

    batch_size: int = 1
    max_tokens: int = 256
    max_padded_tokens: int = 1024
    max_pad_ratio: float = 1.5
    sort_by_length: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError(f"batch_size must be an integer >= 1, got {self.batch_size!r}")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 0:
            raise ValueError(f"max_tokens must be an integer >= 0, got {self.max_tokens!r}")
        if (
            isinstance(self.max_padded_tokens, bool)
            or not isinstance(self.max_padded_tokens, int)
            or self.max_padded_tokens < 0
        ):
            raise ValueError(f"max_padded_tokens must be an integer >= 0, got {self.max_padded_tokens!r}")
        if (
            isinstance(self.max_pad_ratio, bool)
            or not isinstance(self.max_pad_ratio, (int, float))
            or not math.isfinite(float(self.max_pad_ratio))
            or float(self.max_pad_ratio) < 0.0
            or (0.0 < float(self.max_pad_ratio) < 1.0)
        ):
            raise ValueError(
                f"max_pad_ratio must be 0.0 (unlimited) or finite >= 1.0, got {self.max_pad_ratio!r}"
            )
        if not isinstance(self.sort_by_length, bool):
            raise ValueError(f"sort_by_length must be a bool, got {self.sort_by_length!r}")

    @property
    def enabled(self) -> bool:
        return self.batch_size > 1 and self.max_tokens > 0

    def is_eligible(self, prep: Mapping[str, Any]) -> bool:
        """短文マイクロバッチの対象か（画像なし、1 <= n_tokens <= max_tokens、かつ機能有効）。"""
        if not self.enabled or prep.get("pixel_values") is not None:
            return False
        n_tokens = _prep_n_tokens(prep)
        return 1 <= n_tokens <= self.max_tokens


def _prep_n_tokens(prep: Mapping[str, Any]) -> int:
    n_tokens = prep.get("n_tokens")
    if n_tokens is None:
        ids = prep.get("ids")
        return len(ids) if ids is not None else 0
    return int(n_tokens)


def _extract_item_prep(item: Any) -> Mapping[str, Any]:
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], Mapping):
        return item[1]
    raise TypeError(f"Expected (kind, prep) tuple, got {type(item).__name__}")


def pack_short_text_batches(
    items: Sequence[tuple[str, Mapping[str, Any]]],
    cfg: TextBatchConfig,
) -> list[list[tuple[str, Mapping[str, Any]]]]:
    """同一ステップ内の短文アイテムを、上限を守りつつ決定的にマイクロバッチへ詰める。

    - 画像アイテムや空系列が紛れ込んだ場合は ValueError を送出する（防御的検査）。
    - cfg.sort_by_length=True のときは (n_tokens, 元の出現順) で安定ソートし再現性を保つ。
    - 1 件単独でも max_padded_tokens を超える場合は、落とさずに長さ 1 のバッチとして返す。
      B >= 2 のマイクロバッチは必ず batch_size・max_padded_tokens・max_pad_ratio を満たす。
    """
    item_list = list(items)
    indexed: list[tuple[int, tuple[str, Mapping[str, Any]], int]] = []
    for idx, item in enumerate(item_list):
        prep = _extract_item_prep(item)
        if prep.get("pixel_values") is not None:
            raise ValueError("Image item cannot be packed into a short-text micro-batch")
        n_tokens = _prep_n_tokens(prep)
        if n_tokens <= 0:
            raise ValueError(f"Short-text item must have n_tokens >= 1, got {n_tokens}")
        indexed.append((idx, item, n_tokens))

    if not indexed:
        return []
    if not cfg.enabled:
        return [[item] for _idx, item, _length in indexed]

    if cfg.sort_by_length:
        indexed.sort(key=lambda entry: (entry[2], entry[0]))

    batches: list[list[tuple[str, Mapping[str, Any]]]] = []
    cur: list[tuple[str, Mapping[str, Any]]] = []
    cur_max = 0
    cur_real = 0

    for _idx, item, length in indexed:
        if not cur:
            cur = [item]
            cur_max = length
            cur_real = length
            continue

        next_bs = len(cur) + 1
        next_max = length if length > cur_max else cur_max
        next_padded = next_bs * next_max
        next_real = cur_real + length

        fits_bs = next_bs <= cfg.batch_size
        fits_padded = cfg.max_padded_tokens == 0 or next_padded <= cfg.max_padded_tokens
        fits_ratio = cfg.max_pad_ratio == 0.0 or next_padded <= cfg.max_pad_ratio * next_real + 1e-9

        if fits_bs and fits_padded and fits_ratio:
            cur.append(item)
            cur_max = next_max
            cur_real = next_real
        else:
            batches.append(cur)
            cur = [item]
            cur_max = length
            cur_real = length

    if cur:
        batches.append(cur)
    return batches


def partition_step_items(
    step_items: Sequence[tuple[str, Mapping[str, Any]]],
    cfg: TextBatchConfig,
) -> tuple[list[tuple[str, Mapping[str, Any]]], list[list[tuple[str, Mapping[str, Any]]]]]:
    """ステップ内アイテムを (逐次対象, 短文パッキング済みバッチ群) に振り分ける。"""
    singles: list[tuple[str, Mapping[str, Any]]] = []
    eligible: list[tuple[str, Mapping[str, Any]]] = []
    for item in step_items:
        prep = _extract_item_prep(item)
        if cfg.is_eligible(prep):
            eligible.append(item)
        else:
            singles.append(item)
    return singles, pack_short_text_batches(eligible, cfg)


@dataclass
class CollatedTextBatch:
    """右パディング済み短文マイクロバッチのテンソル群。"""

    input_ids: Any
    position_ids: Any
    valid_mask: Any
    last_indices: Any
    lengths: tuple[int, ...]
    max_len: int
    real_tokens: int
    padded_tokens: int
    has_padding: bool
    pad_token_id: int


def resolve_pad_token_id(st: Any) -> int:
    """埋め込み語彙範囲に収まる安全なパディング用トークン ID を決める。"""
    vocab_size: int | None = None
    embed = getattr(st, "embed", None)
    if embed is None:
        lm = getattr(st, "lm", None)
        lm_model = getattr(lm, "model", None)
        embed = getattr(lm_model, "embed_tokens", None)
    weight = getattr(embed, "weight", None)
    if weight is not None and hasattr(weight, "shape") and len(weight.shape) >= 1:
        vocab_size = int(weight.shape[0])

    tok = getattr(st, "tokenizer", None)
    if tok is not None:
        for attr in ("pad_token_id", "eos_token_id"):
            val = getattr(tok, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                if vocab_size is None or val < vocab_size:
                    return int(val)
    return 0


def collate_text_batch(
    preps: Sequence[Mapping[str, Any]],
    pad_token_id: int = 0,
) -> CollatedTextBatch:
    """複数の文字問 prep を右パディングしてバッチ入力と実末尾インデックスを作る。"""
    if not preps:
        raise ValueError("collate_text_batch requires at least one item")
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int) or pad_token_id < 0:
        raise ValueError(f"pad_token_id must be a non-negative int, got {pad_token_id!r}")

    import mlx.core as mx

    rows: list[list[int]] = []
    lengths_list: list[int] = []
    for idx, prep in enumerate(preps):
        if prep.get("pixel_values") is not None:
            raise ValueError(f"Item {idx} contains pixel_values and cannot be text-batched")
        ids = prep.get("ids")
        if not ids:
            raise ValueError(f"Item {idx} has empty token ids")
        int_ids = [int(t) for t in ids]
        rows.append(int_ids)
        lengths_list.append(len(int_ids))

    bsz = len(rows)
    max_len = max(lengths_list)
    padded_rows = [ids + [pad_token_id] * (max_len - len(ids)) for ids in rows]

    input_ids = mx.array(padded_rows, dtype=mx.int32)
    col_pos = mx.arange(max_len, dtype=mx.int32)
    lengths_arr = mx.array(lengths_list, dtype=mx.int32)
    valid_mask = col_pos[None, :] < lengths_arr[:, None]
    pos_2d = mx.where(
        valid_mask,
        mx.broadcast_to(col_pos[None, :], (bsz, max_len)),
        mx.zeros((bsz, max_len), dtype=mx.int32),
    )
    # 3D contiguous 配列 (3, B, S) にして、GPU の fused MRoPE カーネルと純 MLX 経路の両方で安全に参照できるようにする。
    position_ids = mx.contiguous(mx.broadcast_to(pos_2d[None, :, :], (3, bsz, max_len)))
    last_indices = mx.array([length - 1 for length in lengths_list], dtype=mx.int32)

    lengths = tuple(lengths_list)
    real_tokens = sum(lengths_list)
    padded_tokens = bsz * max_len
    has_padding = any(length < max_len for length in lengths_list)

    return CollatedTextBatch(
        input_ids=input_ids,
        position_ids=position_ids,
        valid_mask=valid_mask,
        last_indices=last_indices,
        lengths=lengths,
        max_len=max_len,
        real_tokens=real_tokens,
        padded_tokens=padded_tokens,
        has_padding=has_padding,
        pad_token_id=pad_token_id,
    )


def should_checkpoint_text_batch(
    st: Any,
    preps: Sequence[Mapping[str, Any]],
    padded_len: int,
) -> bool:
    """バッチ全体の総トークン数（B * S_pad）に基づいて勾配再計算を行うか判定する。"""
    if not getattr(st, "grad_checkpoint", False):
        return False
    model = getattr(st, "model", None)
    if model is None or not getattr(model, "training", False):
        return False
    if any(prep.get("pixel_values") is not None for prep in preps):
        return True
    skip = int(getattr(st, "grad_checkpoint_skip_text_tokens", 0) or 0)
    if skip <= 0:
        return True
    return (len(preps) * int(padded_len)) > skip


def forward_text_batch_hidden(
    st: Any,
    batch: CollatedTextBatch,
    *,
    use_checkpoint: bool | None = None,
):
    """右パディング済みバッチを言語モデルに通し、最終正規化後の隠れ状態 (B, S, D) を返す。"""
    import mlx.core as mx
    from mlx_vlm.models.base import create_attention_mask

    embed = getattr(st, "embed", None)
    if embed is None:
        embed = st.lm.model.embed_tokens
    emb = mx.stop_gradient(embed(batch.input_ids))

    lm_model = st.lm.model
    fa_mask = create_attention_mask(emb, None)
    ssm_mask = batch.valid_mask if batch.has_padding else None

    # CPU では fused_apply=True の層があっても Metal カーネルを呼ばず純 MLX の cos/sin を事前計算する。
    use_fused_rope = mx.default_device() == mx.gpu
    position_embeddings = None
    for layer in lm_model.layers:
        if not layer.is_linear:
            rotary = layer.self_attn.rotary_emb
            if not (use_fused_rope and getattr(rotary, "fused_apply", False)):
                position_embeddings = rotary(emb, batch.position_ids)
            break

    if use_checkpoint is None:
        ckpt = bool(getattr(st, "grad_checkpoint", False) and getattr(st.model, "training", False))
    else:
        ckpt = bool(use_checkpoint)

    h = emb
    for layer in lm_model.layers:
        mask = ssm_mask if layer.is_linear else fa_mask
        if ckpt:

            def inner(params, x, _layer=layer, _mask=mask):
                _layer.update(params)
                return _layer(
                    x,
                    mask=_mask,
                    cache=None,
                    position_ids=batch.position_ids,
                    position_embeddings=position_embeddings,
                )

            h = mx.checkpoint(inner)(layer.trainable_parameters(), h)
        else:
            h = layer(
                h,
                mask=mask,
                cache=None,
                position_ids=batch.position_ids,
                position_embeddings=position_embeddings,
            )

    return lm_model.norm(h)


def batch_label_logits(
    st: Any,
    preps: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int | None = None,
    use_checkpoint: bool | None = None,
):
    """バッチ内各行の実末尾（L_i - 1）隠れ状態から各行の選択肢 logits を返す。"""
    import mlx.core as mx

    if pad_token_id is None:
        pad_token_id = resolve_pad_token_id(st)
    batch = collate_text_batch(preps, pad_token_id=pad_token_id)
    if use_checkpoint is None:
        use_checkpoint = should_checkpoint_text_batch(st, preps, batch.max_len)

    h = forward_text_batch_hidden(st, batch, use_checkpoint=use_checkpoint)
    row_idx = mx.arange(len(preps), dtype=mx.int32)
    hl = h[row_idx, batch.last_indices].astype(mx.float32)

    label_rows_by_key: dict[Any, Any] = {}
    logits_list = []
    for i, prep in enumerate(preps):
        lkey = prep.get("label_key")
        if lkey is not None and lkey in label_rows_by_key:
            rows = label_rows_by_key[lkey]
        else:
            rows = st.label_rows(prep)
            if lkey is not None:
                label_rows_by_key[lkey] = rows
        logits_list.append(rows @ hl[i])

    return logits_list, batch, bool(use_checkpoint)


def batch_distill_loss(
    st: Any,
    items: Sequence[tuple[str, Mapping[str, Any]]],
    weights_by_kind: Mapping[str, Mapping[str, float]],
    *,
    pad_token_id: int | None = None,
    use_checkpoint: bool | None = None,
):
    """バッチ内各問の損失と合計損失を返す。合計損失の勾配は逐次加算の勾配と等価。"""
    import mlx.core as mx
    from .h2o_student import distill_loss

    preps = [prep for _kind, prep in items]
    logits_list, batch, used_ckpt = batch_label_logits(
        st,
        preps,
        pad_token_id=pad_token_id,
        use_checkpoint=use_checkpoint,
    )
    losses = [
        distill_loss(z, prep, **weights_by_kind[kind])[0]
        for (kind, prep), z in zip(items, logits_list)
    ]
    per_item_losses = mx.stack(losses)
    total_loss = mx.sum(per_item_losses)
    meta = {
        "batch_size": len(items),
        "max_len": batch.max_len,
        "real_tokens": batch.real_tokens,
        "padded_tokens": batch.padded_tokens,
        "has_padding": batch.has_padding,
        "used_checkpoint": used_ckpt,
    }
    return total_loss, per_item_losses, meta


@dataclass
class TextBatchStats:
    """ログ区間ごとの短文バッチ統計。"""

    batches: int = 0
    batched_items: int = 0
    singleton_items: int = 0
    real_tokens: int = 0
    padded_tokens: int = 0
    max_padded_tokens_seen: int = 0
    max_batch_size_seen: int = 0

    def record_batch(self, batch_size: int, real_tokens: int, padded_tokens: int) -> None:
        self.batches += 1
        self.batched_items += int(batch_size)
        self.real_tokens += int(real_tokens)
        self.padded_tokens += int(padded_tokens)
        self.max_padded_tokens_seen = max(self.max_padded_tokens_seen, int(padded_tokens))
        self.max_batch_size_seen = max(self.max_batch_size_seen, int(batch_size))

    def record_singleton(self, n_tokens: int) -> None:
        self.singleton_items += 1
        self.real_tokens += int(n_tokens)
        self.padded_tokens += int(n_tokens)
        self.max_padded_tokens_seen = max(self.max_padded_tokens_seen, int(n_tokens))
        self.max_batch_size_seen = max(self.max_batch_size_seen, 1)

    def to_dict(self) -> dict[str, Any]:
        pad_ratio = round(self.padded_tokens / self.real_tokens, 4) if self.real_tokens else 0.0
        return {
            "batches": self.batches,
            "batched_items": self.batched_items,
            "singleton_items": self.singleton_items,
            "real_tokens": self.real_tokens,
            "padded_tokens": self.padded_tokens,
            "pad_ratio": pad_ratio,
            "max_padded_tokens_seen": self.max_padded_tokens_seen,
            "max_batch_size_seen": self.max_batch_size_seen,
        }

    def reset(self) -> None:
        self.batches = 0
        self.batched_items = 0
        self.singleton_items = 0
        self.real_tokens = 0
        self.padded_tokens = 0
        self.max_padded_tokens_seen = 0
        self.max_batch_size_seen = 0


class TextBatchRunner:
    """nn.value_and_grad を再利用して短文マイクロバッチの損失和と勾配和を計算する。"""

    def __init__(self, st: Any, config: TextBatchConfig, *, pad_token_id: int | None = None):
        import mlx.nn as nn

        self.st = st
        self.config = config
        self.pad_token_id = resolve_pad_token_id(st) if pad_token_id is None else int(pad_token_id)
        self.stats = TextBatchStats()
        self._holder: dict[str, Any] = {}

        def _loss_fn():
            total, per_losses, meta = batch_distill_loss(
                self.st,
                self._holder["items"],
                self._holder["weights"],
                pad_token_id=self.pad_token_id,
            )
            self._holder["meta"] = meta
            return total, per_losses

        self._vg = nn.value_and_grad(self.st.model, _loss_fn)

    def value_and_grad(
        self,
        items: Sequence[tuple[str, Mapping[str, Any]]],
        weights_by_kind: Mapping[str, Mapping[str, float]],
        *,
        flag_fn: Any = None,
    ) -> tuple[list[float], Any, dict[str, Any]]:
        import mlx.core as mx

        self._holder["items"] = list(items)
        self._holder["weights"] = weights_by_kind
        try:
            (total_loss, per_losses), grads = self._vg()
            meta = dict(self._holder["meta"])
            if flag_fn is not None:
                ok_arr = flag_fn(grads)
                mx.eval(total_loss, per_losses, grads, ok_arr)
                meta["finite_ok"] = bool(ok_arr.item()) if hasattr(ok_arr, "item") else bool(ok_arr)
            else:
                mx.eval(total_loss, per_losses, grads)
        finally:
            self._holder.clear()

        self.stats.record_batch(meta["batch_size"], meta["real_tokens"], meta["padded_tokens"])
        return [float(x) for x in per_losses.tolist()], grads, meta

    def record_singleton(self, n_tokens: int) -> None:
        self.stats.record_singleton(n_tokens)

    def flush_stats(self) -> dict[str, Any]:
        out = self.stats.to_dict()
        self.stats.reset()
        return out
