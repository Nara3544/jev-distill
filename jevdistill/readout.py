"""MLX で「1回の順伝播 → ラベルトークンの確率」を読む部分（Apple Silicon 専用）。

教師・生徒・常駐サーバーのすべてがこれを使う。
全位置の語彙ロジットは作らず、最後の位置の隠れ状態だけに出力層をかけるので軽い。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx

from .prompt import build_prompt
from .schema import LABELS


def _parts(model):
    m = model
    if hasattr(m, "language_model"):
        m = m.language_model
    backbone = getattr(m, "model", None)
    head = getattr(m, "lm_head", None)
    if head is None and backbone is not None and hasattr(backbone, "embed_tokens"):
        head = backbone.embed_tokens.as_linear
    return backbone, head


@dataclass
class Encoded:
    ids: list[int]
    n_options: int


class Reader:
    def __init__(self, model, tokenizer, max_tokens: int = 6000):
        self.model = model
        self.tok = tokenizer
        self.max_tokens = max_tokens
        self.backbone, self.head = _parts(model)
        self.label_ids = []
        for lab in LABELS:
            ids = self.tok.encode(lab, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"label {lab!r} is not a single token for this tokenizer: {ids}")
            self.label_ids.append(ids[0])
        pad = getattr(self.tok, "pad_token_id", None)
        self.pad_id = pad if pad is not None else (self.tok.eos_token_id or 0)

    def encode(self, rec: dict) -> Encoded | None:
        text = build_prompt(rec, self.tok)
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) > self.max_tokens:
            return None  # SII と同じく、長すぎる入力は切らずに除外する
        return Encoded(ids, len(rec["options"]))

    def label_logits(self, batch: list[Encoded]) -> mx.array:
        """返り値: (B, n_labels) の生ロジット。勾配も流れる（学習で使う）。"""
        L = max(len(e.ids) for e in batch)
        arr = [e.ids + [self.pad_id] * (L - len(e.ids)) for e in batch]
        x = mx.array(arr)
        last = mx.array([len(e.ids) - 1 for e in batch])
        if self.backbone is not None and self.head is not None:
            h = self.backbone(x)                       # (B, L, D)
            h_last = h[mx.arange(len(batch)), last]    # (B, D)
            logits = self.head(h_last)                 # (B, V)
        else:  # 構造が分からないモデル用の遅い経路
            logits = self.model(x)[mx.arange(len(batch)), last]
        lab = mx.array(self.label_ids)
        return logits[:, lab].astype(mx.float32)

    @staticmethod
    def masked_log_softmax(label_logits: mx.array, n_opts: list[int]) -> mx.array:
        """選択肢の数より後ろのラベルを -inf にして、選択肢だけで正規化する。"""
        B, K = label_logits.shape
        col = mx.arange(K)[None, :]
        mask = col < mx.array(n_opts)[:, None]
        z = mx.where(mask, label_logits, mx.array(-1e9, dtype=mx.float32))
        return z - mx.logsumexp(z, axis=-1, keepdims=True)

    def predict(self, recs: list[dict], temperature: float = 1.0) -> list[dict | None]:
        """推論用。各問の {logprobs, probs} を返す（長すぎる問は None）。"""
        enc = [self.encode(r) for r in recs]
        keep = [i for i, e in enumerate(enc) if e is not None]
        out: list[dict | None] = [None] * len(recs)
        if not keep:
            return out
        batch = [enc[i] for i in keep]
        n = [e.n_options for e in batch]
        lg = self.label_logits(batch) / temperature
        lp = self.masked_log_softmax(lg, n)
        mx.eval(lp)
        lp = lp.tolist()
        for j, i in enumerate(keep):
            row = lp[j][: n[j]]
            # 温度をあとでかけ直せるよう、温度1の対数確率も保存する
            out[i] = {"logprobs": row, "probs": [math.exp(v) for v in row]}
        return out


def load_reader(model_path: str, adapter_path: str | None = None, max_tokens: int = 6000) -> Reader:
    from mlx_lm import load
    model, tok = load(model_path, adapter_path=adapter_path)
    model.eval()
    return Reader(model, tok, max_tokens=max_tokens)
