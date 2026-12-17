"""H2O-Lightning-4B（手元の MLX 8bit 版）を生徒にして、LoRA で追加学習・評価するための部品。.venv-h2o で動かす。

読み出しは本番（vendor/h2o-lightning-mlx の facade + 公式 shim）と同じにする:
  - 問いの文字列は shim の関数で作る（jevdistill/h2o_prompt.py）。
  - 画像は facade と同じく processor(text, images, max_pixels=serve_config の image.max_pixels) で前処理する。
  - "Answer:" の位置の最終隠れ状態に、ラベル（" A", " B", …）の行だけを float32 で掛ける。
    shim は softmax(log-softmax / T) を返すので、語彙全体の正規化項は打ち消し合い、ラベルの行だけで同じ確率になる。
  - 温度は serve_config.json の one-way の値（choice 0.75 / noul 0.8 / score 0.65、画像は 1.0）。
    学習もこの温度をかけた「配られる確率」で教師に合わせる（温度の表は変えずに済む）。

学習:
  - 重み（8bit）は凍結し、言語側の線形層に LoRA を足す。画像の塔（vision_tower）は凍結し、勾配も通さない。
  - 学習中は model.train() で Gated DeltaNet が微分できる chunked 版の計算になる（推論は Metal カーネル）。
  - アダプタは runs/ の下にだけ保存する。models/ と vendor/ には書き込まない。

two-way（双方向）読み: 追加学習した重みは shim の起動時の確かめ（公開時の probe との差 0.05 以内）を通らない見込みなので、
生徒は one-way で使う前提にする。ここでも one-way だけを扱う。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .h2o_prompt import DEFAULT_MODEL, H2OPrompt, permute, row_to_question

LORA_KEYS_DEFAULT = (
    # full attention（8層）
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    # Gated DeltaNet（24層）。in_proj_a / in_proj_b（ゲート）は触らない
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
    # MLP
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


def _get(obj, dotted):
    for p in dotted.split("."):
        obj = getattr(obj, p, None)
        if obj is None:
            return None
    return obj


def _set(obj, dotted, value):
    parts = dotted.split(".")
    for p in parts[:-1]:
        obj = getattr(obj, p)
    setattr(obj, parts[-1], value)


class H2OStudent:
    def __init__(self, model_dir: str = DEFAULT_MODEL):
        from mlx_vlm import load
        from transformers import AutoTokenizer

        self.model_dir = model_dir
        self.prompt = H2OPrompt(model_dir)
        t0 = time.time()
        self.model, self.processor = load(model_dir)
        tok_dir = os.path.join(model_dir, "tokenizer")
        # facade と同じく、同梱の学習時トークナイザで文字も画像の問いも数える
        self.tokenizer = AutoTokenizer.from_pretrained(tok_dir if os.path.isdir(tok_dir) else model_dir)
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer = self.tokenizer
        self.load_seconds = time.time() - t0
        self.lm = self.model.language_model
        self.embed = self.lm.model.embed_tokens
        self.label_ids = self.prompt.label_token_ids(self.encode)
        im = self.prompt.cfg.get("image", {})
        self.max_pixels = int(im.get("max_pixels", 1638400))
        ip = self.processor.image_processor
        self.min_pixels = int(getattr(ip, "min_pixels", None) or (getattr(ip, "size", None) or {}).get("shortest_edge", 65536))
        self.lora_config = None
        self._vision_cache: dict = {}
        self.model.eval()
        # Only the experimental eval path fills this cache. Embeddings must stay frozen.
        self._label_cache = None

    # ------------------------------------------------------------------ 文字
    def encode(self, text: str):
        return self.tokenizer.encode(text, add_special_tokens=False)

    # ------------------------------------------------------------------ LoRA
    def add_lora(self, rank=16, scale=2.0, dropout=0.0, keys=LORA_KEYS_DEFAULT, layers=None):
        """言語側の層に LoRA を足す。それ以外（8bit の重み、画像の塔、埋め込み）は凍結。"""
        from mlx_vlm.trainer.peft import LoRALinear

        self._label_cache = None
        self.model.freeze()
        blocks = self.lm.model.layers
        idx = list(range(len(blocks))) if layers is None else list(layers)
        n = 0
        for i in idx:
            for k in keys:
                lin = _get(blocks[i], k)
                if lin is None or not isinstance(lin, (nn.Linear, nn.QuantizedLinear)):
                    continue
                _set(blocks[i], k, LoRALinear.from_base(lin, r=rank, dropout=dropout, scale=scale))
                n += 1
        self.lora_config = {"rank": rank, "scale": scale, "dropout": dropout, "keys": list(keys), "layers": idx,
                            "n_modules": n}
        return n

    def trainable_count(self):
        return sum(v.size for _, v in tree_flatten(self.model.trainable_parameters()))

    def save_adapters(self, out_dir: str, extra: dict | None = None):
        os.makedirs(out_dir, exist_ok=True)
        w = dict(tree_flatten(self.model.trainable_parameters()))
        mx.save_safetensors(os.path.join(out_dir, "adapters.safetensors"), w)
        cfg = {"base_model_dir": os.path.relpath(self.model_dir, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
               "base_revision": _read(os.path.join(self.model_dir, ".h2o_revision")),
               "lora": self.lora_config, **(extra or {})}
        json.dump(cfg, open(os.path.join(out_dir, "adapter_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def load_adapters(self, adapter_dir: str):
        cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8"))
        lc = cfg["lora"]
        self.add_lora(rank=lc["rank"], scale=lc["scale"], dropout=0.0, keys=lc["keys"], layers=lc["layers"])
        self.model.load_weights(os.path.join(adapter_dir, "adapters.safetensors"), strict=False)
        self.model.eval()
        return cfg

    # ------------------------------------------------------------------ 入力の準備
    def prepare(self, row: dict) -> dict:
        """共通形式の行、または画像つきの行（"q" に shim の問い、"images" に画像のパス）を、前向き計算の入力にする。

        返す dict: ids, pixel_values, grid, image_key, label_tok, T, perm, target/gold/ref（shim の順）, n_tokens
        """
        if "q" in row:
            q = row["q"]
            names = None
            perm = None
        else:
            q, perm = row_to_question(row)
        images = row.get("images") or []
        if images:
            text, names, labels = self.prompt.image_prompt(row.get("state", ""), q, len(images))
            pil = [_open_image(p) for p in images]
            out = self.processor(text=[text], images=pil, return_tensors="np",
                                 max_pixels=self.max_pixels, min_pixels=self.min_pixels)
            ids = [int(x) for x in out["input_ids"][0]]
            pv, grid = mx.array(out["pixel_values"]), mx.array(out["image_grid_thw"])
            key = _image_key(images, self.max_pixels)
        else:
            text, names, labels = self.prompt.text_prompt(row.get("state", ""), q)
            ids, pv, grid, key = self.encode(text), None, None, None
        if perm is None:
            perm = list(range(len(names)))
        tvec = lambda k: permute(row.get(k), perm) if row.get(k) is not None else None  # noqa: E731
        label_ids = tuple(self.label_ids[l] for l in labels)
        return {
            "ids": ids, "pixel_values": pv, "grid": grid, "image_key": key,
            "label_tok": mx.array(label_ids, dtype=mx.int32), "label_ids": label_ids,
            "names": names, "type": q.get("type", "choice"),
            "T": self.prompt.temperature_for(q.get("type", "choice"), bool(images)),
            "perm": perm, "target": tvec("target"), "gold": tvec("gold"), "ref": tvec("ref"),
            "n_tokens": len(ids),
        }

    def _image_features(self, prep):
        """画像の塔の出力（凍結）。同じ画像は1回だけ計算して使い回す（学習の速さのため。値は毎回計算と同じ）。"""
        key = prep["image_key"]
        if key in self._vision_cache:
            return self._vision_cache[key]
        vt = self.model.vision_tower
        dtype = vt.patch_embed.proj.weight.dtype
        feats, _ = vt(prep["pixel_values"].astype(dtype), prep["grid"])
        feats = mx.stop_gradient(feats)
        mx.eval(feats)
        if len(self._vision_cache) > 512:
            self._vision_cache.clear()
        self._vision_cache[key] = feats
        return feats

    # ------------------------------------------------------------------ 前向き計算
    @staticmethod
    def _label_rows(embed, ids):
        if getattr(embed, "scales", None) is not None:
            rows = mx.dequantize(embed.weight[ids], embed.scales[ids], embed.biases[ids],
                                 group_size=embed.group_size, bits=embed.bits,
                                 mode=getattr(embed, "mode", "affine"))
        else:
            rows = embed.weight[ids]
        return mx.stop_gradient(rows.astype(mx.float32))

    def _readout_rows(self, prep, use_label_cache):
        """Keep the exact FP32 matrix originally used for each supported label count."""
        embed, tok = self.embed, prep["label_tok"]
        if not use_label_cache:
            return self._label_rows(embed, tok)
        if self.model.training:
            self._label_cache = None
            return self._label_rows(embed, tok)
        scales = getattr(embed, "scales", None)
        ids = prep.get("label_ids", ())
        n = len(ids)
        # The shim normally returns a prefix of its fixed labels. Other orders
        # take the original path rather than inducing new cache entries.
        if scales is None or not 1 <= n <= 8 or ids != tuple(self.label_ids.values())[:n]:
            return self._label_rows(embed, tok)
        spec = (embed.group_size, embed.bits, getattr(embed, "mode", "affine"))
        # Bounded independently of the input set: sum(1..8) rows total.
        if 36 * scales.shape[-1] * spec[0] * 4 > 1024 * 1024:
            return self._label_rows(embed, tok)
        weights = (embed.weight, scales, embed.biases)
        cached = self._label_cache
        if cached is None or not all(a is b for a, b in zip(cached[0], weights)) or cached[1] != spec:
            cached = self._label_cache = (weights, spec, {})
        slots = cached[2]
        if n not in slots or slots[n][0] != ids:
            rows = self._label_rows(embed, tok)
            mx.eval(rows)
            slots[n] = (ids, rows)
        return slots[n][1]

    def label_logits(self, prep, use_vision_cache=True, *, use_label_cache=False):
        """ラベルの行の logits（float32、shim の順）。facade の one-way の読み出しと同じ計算（接頭辞キャッシュなし）。"""
        input_ids = mx.array([prep["ids"]], dtype=mx.int32)
        if prep["pixel_values"] is not None:
            kw = {"image_grid_thw": prep["grid"]}
            if use_vision_cache:
                kw["cached_image_features"] = self._image_features(prep)
            feats = self.model.get_input_embeddings(input_ids, pixel_values=prep["pixel_values"], **kw)
        else:
            feats = self.model.get_input_embeddings(input_ids)
        emb, pos = mx.stop_gradient(feats.inputs_embeds), feats.position_ids
        if pos is None:
            pos = mx.arange(len(prep["ids"]), dtype=mx.int32)[None]
        if pos.ndim == 2:
            pos = mx.broadcast_to(pos[None], (3,) + tuple(pos.shape))
        cache = self.lm.make_cache()
        h = self.lm.model(input_ids, inputs_embeds=emb, cache=cache, position_ids=pos)
        hl = h[0, -1].astype(mx.float32)
        return self._readout_rows(prep, use_label_cache) @ hl

    def predict(self, prep, use_vision_cache=False, *, use_label_cache=False):
        """配られる確率（shim の順、温度つき）。評価用。画像の塔は毎回計算する（本番と同じ）。"""
        z = self.label_logits(prep, use_vision_cache=use_vision_cache, use_label_cache=use_label_cache)
        p = mx.softmax(z / prep["T"])
        mx.eval(p)
        return [float(x) for x in p.tolist()]


# ---------------------------------------------------------------- 損失
def distill_loss(z, prep, w_teacher=1.0, w_gold=0.1, w_ref=1.0):
    """z: ラベルの logits。配られる確率 softmax(z/T) を、
      target（SII の教師分布）に KL、gold（正解）に交差エントロピー、ref（元の H2O の確率）に KL で合わせる。
    ある項目だけを使う（無い項は 0）。戻り値は (loss, 内訳)。"""
    logp = z / prep["T"]
    logp = logp - mx.logsumexp(logp)
    loss = mx.array(0.0)
    parts = {}

    def kl(t):
        t = mx.array(t, dtype=mx.float32)
        t = t / mx.sum(t)
        return mx.sum(mx.where(t > 0, t * (mx.log(mx.maximum(t, 1e-12)) - logp), 0.0))

    if prep.get("target") is not None and w_teacher:
        v = kl(prep["target"])
        loss = loss + w_teacher * v
        parts["kl_teacher"] = v
    if prep.get("gold") is not None and w_gold:
        g = mx.array(prep["gold"], dtype=mx.float32)
        v = -mx.sum(g / mx.sum(g) * logp)
        loss = loss + w_gold * v
        parts["ce_gold"] = v
    if prep.get("ref") is not None and w_ref:
        v = kl(prep["ref"])
        loss = loss + w_ref * v
        parts["kl_ref"] = v
    return loss, parts


# ---------------------------------------------------------------- 小物
def _read(path):
    try:
        return open(path, encoding="utf-8").read().strip()
    except OSError:
        return None


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve(path):
    """画像のパス。相対パスはプロジェクトの根からとみなす。"""
    return path if os.path.isabs(path) else os.path.join(_ROOT, path)


def _open_image(path):
    from PIL import Image

    im = Image.open(resolve(path))
    im.load()
    return im.convert("RGB")


def _image_key(paths, max_pixels):
    h = hashlib.sha256(str(max_pixels).encode())
    for p in paths:
        p = resolve(p)
        st = os.stat(p)
        h.update(f"{p}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()


def entropy(p):
    return -sum(x * math.log(x) for x in p if x > 0)
