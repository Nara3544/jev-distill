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

import json
import math
import os
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .feature_cache import FeatureCache, image_key, processor_fingerprint, source_key
from .h2o_prompt import DEFAULT_MODEL, H2OPrompt, permute, row_to_question
from .vision_disk_cache import (
    DiskFeatureCache,
    grid_tuple,
    make_disk_entry_key,
    normalize_grid,
    vision_weights_fingerprint,
)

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
        self.configure_cache()
        self.profile = None
        self.cache_labels = False
        self._label_weights = None
        self._labels = {}
        # 学習時の層ごとの再計算（勾配チェックポイント）。True のとき、学習モード（model.training）の前向き計算は
        # 可変の cache を使わずに層を1つずつ mx.checkpoint で包んで回す（逆伝播で層の中を計算し直す）。推論は従来どおり。
        self.grad_checkpoint = False
        # 0 のときは短文も含めて常に全層再計算（従来の既定）。N > 0 のときは画像以外の文字問で n_tokens <= N だけ再計算を省く。
        self.grad_checkpoint_skip_text_tokens = 0
        self._vision_disk_cache = None
        self._vision_disk_enabled = False
        self._vision_fp_cache = None
        self._processor_fp_entry = None
        self.model.eval()

    # ------------------------------------------------------------------ 文字
    def encode(self, text: str):
        return self.tokenizer.encode(text, add_special_tokens=False)

    # ------------------------------------------------------------------ LoRA
    def add_lora(self, rank=16, scale=2.0, dropout=0.0, keys=LORA_KEYS_DEFAULT, layers=None):
        """言語側の層に LoRA を足す。それ以外（8bit の重み、画像の塔、埋め込み）は凍結。"""
        from mlx_vlm.trainer.peft import LoRALinear

        self._labels.clear()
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

    def configure_cache(self, count=256, budget=256 << 20):
        """画像特徴の LRU を作り直す（中身と統計も捨てる）。count か budget が 0 なら無効で、キーの計算もしない。"""
        self._vision_cache = FeatureCache(count, budget)

    def configure_disk_cache(self, cache_dir=None, max_bytes=0, max_count=2048):
        """凍結画像特徴のディスクキャッシュを設定する（空文字または上限 0 で無効）。"""
        if cache_dir and max_bytes > 0 and max_count > 0:
            self._vision_disk_cache = DiskFeatureCache(cache_dir, max_bytes=max_bytes, max_count=max_count)
            self._vision_disk_enabled = self._vision_disk_cache.enabled
        else:
            self._vision_disk_cache = None
            self._vision_disk_enabled = False

    def set_disk_cache_enabled(self, enabled: bool):
        disk = getattr(self, "_vision_disk_cache", None)
        self._vision_disk_enabled = bool(enabled) and bool(disk is not None and disk.enabled)

    def _disk_cache_active(self) -> bool:
        disk = getattr(self, "_vision_disk_cache", None)
        return bool(getattr(self, "_vision_disk_enabled", False) and disk is not None and disk.enabled)

    def _processor_fp_cached(self) -> str:
        cached = getattr(self, "_processor_fp_entry", None)
        if cached is not None and cached[0] is self.processor:
            return cached[1]
        fp = processor_fingerprint(self.processor)
        self._processor_fp_entry = (self.processor, fp)
        self._processor_fp = fp
        return fp

    def vision_fingerprint(self) -> tuple[str, str]:
        """現在の画像塔の重みと dtype の指紋 (weights_fp, dtype_str) を返す（差し替え時は再計算）。"""
        vt = self.model.vision_tower
        dtype_str = str(vt.patch_embed.proj.weight.dtype)
        cached = getattr(self, "_vision_fp_cache", None)
        if cached is not None:
            owners, weights_fp, cached_dtype = cached
            if cached_dtype == dtype_str and owners[0] is vt and owners[2] == getattr(vt, "_fp_tag", None):
                if callable(getattr(vt, "parameters", None)):
                    cur_items = sorted(
                        ((k, v) for k, v in tree_flatten(vt.parameters()) if isinstance(v, mx.array)),
                        key=lambda kv: kv[0],
                    )
                    cur_arrs = [v for _, v in cur_items] or [vt.patch_embed.proj.weight]
                else:
                    cur_arrs = [vt.patch_embed.proj.weight]
                if len(cur_arrs) == len(owners) - 3 and all(a is b for a, b in zip(cur_arrs, owners[3:])):
                    return weights_fp, cached_dtype
        weights_fp, dtype_str, owners = vision_weights_fingerprint(vt, getattr(self, "model_dir", None))
        self._vision_fp_cache = (owners, weights_fp, dtype_str)
        return weights_fp, dtype_str

    def _vision_source_key(self, pil):
        """有効なときだけ、元画像の画素と前処理設定からキーを作る（processor 出力の約 1/8 の量を読むだけ）。"""
        if not self._vision_cache.enabled and not self._disk_cache_active():
            return None
        return source_key(pil, (self.min_pixels, self.max_pixels), self._processor_fp_cached())

    def should_grad_checkpoint(self, prep: dict) -> bool:
        """学習時に層ごとの再計算（grad_checkpoint）を使うか。画像と長い文字問は常に True。"""
        if not getattr(self, "grad_checkpoint", False) or not self.model.training:
            return False
        if prep.get("pixel_values") is not None:
            return True
        skip = int(getattr(self, "grad_checkpoint_skip_text_tokens", 0) or 0)
        if skip <= 0:
            return True
        n_tokens = prep.get("n_tokens") if prep.get("n_tokens") is not None else len(prep["ids"])
        return int(n_tokens) > skip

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
        self._labels.clear()
        self.configure_cache(self._vision_cache.count, self._vision_cache.budget)
        self.model.load_weights(os.path.join(adapter_dir, "adapters.safetensors"), strict=False)
        self.model.eval()
        return cfg

    # ------------------------------------------------------------------ 入力の準備
    def _mark(self, stage):
        if self.profile is not None:
            mx.synchronize()
            self.profile(stage)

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
            self._mark("decode")
            out = self.processor(text=[text], images=pil, return_tensors="np",
                                 max_pixels=self.max_pixels, min_pixels=self.min_pixels)
            ids = [int(x) for x in out["input_ids"][0]]
            pv, grid = mx.array(out["pixel_values"]), mx.array(out["image_grid_thw"])
            key = self._vision_source_key(pil)
        else:
            text, names, labels = self.prompt.text_prompt(row.get("state", ""), q)
            ids, pv, grid, key = self.encode(text), None, None, None
        if perm is None:
            perm = list(range(len(names)))
        tvec = lambda k: permute(row.get(k), perm) if row.get(k) is not None else None  # noqa: E731
        return {
            "ids": ids, "pixel_values": pv, "grid": grid, "image_key": key,
            "label_key": tuple(self.label_ids[l] for l in labels),
            "label_tok": mx.array([self.label_ids[l] for l in labels], dtype=mx.int32),
            "names": names, "type": q.get("type", "choice"),
            "T": self.prompt.temperature_for(q.get("type", "choice"), bool(images)),
            "perm": perm, "target": tvec("target"), "gold": tvec("gold"), "ref": tvec("ref"),
            "n_tokens": len(ids),
        }

    def _image_features(self, prep):
        """画像の塔の出力（凍結）。同じ画像は1回だけ計算して使い回す（学習の速さのため。値は毎回計算と同じ）。"""
        mem_on = self._vision_cache.enabled
        disk_on = self._disk_cache_active()
        key = prep["image_key"]
        if key is None and (mem_on or disk_on):
            # prepare の時点ではキャッシュが無効だった入力。processor の出力から作る（予備の経路）
            key = image_key({"pixel_values": prep["pixel_values"], "image_grid_thw": prep["grid"]},
                            (self.min_pixels, self.max_pixels))
            prep["image_key"] = key
        if mem_on or disk_on:
            weights_fp, dtype_str = self.vision_fingerprint()
            proc_fp = self._processor_fp_cached()
            grid_list = normalize_grid(prep.get("grid"))
            limits = (self.min_pixels, self.max_pixels)
            mem_key = (key, proc_fp, limits, weights_fp, dtype_str, grid_tuple(grid_list))
            if mem_on:
                cached = self._vision_cache.get(mem_key)
                if cached is not None:
                    return cached
            if disk_on:
                disk_key = make_disk_entry_key(key, proc_fp, limits, weights_fp, dtype_str, grid_list)
                cached = self._vision_disk_cache.get(disk_key, expected_dtype=dtype_str, expected_grid=grid_list)
                if cached is not None:
                    cached = mx.stop_gradient(cached)
                    if mem_on:
                        self._vision_cache.put(mem_key, cached)
                    return cached
        vt = self.model.vision_tower
        dtype = vt.patch_embed.proj.weight.dtype
        feats, _ = vt(prep["pixel_values"].astype(dtype), prep["grid"])
        feats = mx.stop_gradient(feats)
        mx.eval(feats)
        if disk_on:
            self._vision_disk_cache.put(disk_key, feats, grid=grid_list)
        if mem_on:
            self._vision_cache.put(mem_key, feats)
        return feats

    # ------------------------------------------------------------------ 前向き計算
    def label_logits(self, prep, use_vision_cache=True):
        """ラベルの行の logits（float32、shim の順）。facade の one-way の読み出しと同じ計算（接頭辞キャッシュなし）。"""
        input_ids = mx.array([prep["ids"]], dtype=mx.int32)
        if prep["pixel_values"] is not None:
            kw = {"image_grid_thw": prep["grid"]}
            if use_vision_cache:
                image_features = prep.get("frozen_image_features")
                kw["cached_image_features"] = self._image_features(prep) if image_features is None else image_features
            feats = self.model.get_input_embeddings(input_ids, pixel_values=prep["pixel_values"], **kw)
        else:
            feats = self.model.get_input_embeddings(input_ids)
        if self.profile is not None:
            mx.eval(feats.inputs_embeds)
            self._mark("vision_and_embedding")
        emb, pos = mx.stop_gradient(feats.inputs_embeds), feats.position_ids
        if pos is None:
            pos = mx.arange(len(prep["ids"]), dtype=mx.int32)[None]
        if pos.ndim == 2:
            pos = mx.broadcast_to(pos[None], (3,) + tuple(pos.shape))
        if self.model.training:
            if self.should_grad_checkpoint(prep):
                h = self._forward_checkpointed(emb, pos)
            else:
                h = self.lm.model(input_ids, inputs_embeds=emb, cache=None, position_ids=pos)
        else:
            cache = self.lm.make_cache()
            h = self.lm.model(input_ids, inputs_embeds=emb, cache=cache, position_ids=pos)
        hl = h[0, -1].astype(mx.float32)
        if self.profile is not None:
            mx.eval(hl)
            self._mark("prefill")
        return self.label_rows(prep) @ hl

    def _forward_checkpointed(self, emb, pos):
        """Qwen3_5Model.__call__ と同じ計算を、cache なし（1本の系列を頭から全部）で層ごとに mx.checkpoint して行う。

        - 可変の cache を渡さない: 再計算のたびに cache が書き換わる（conv の状態・KV が二重に進む）のを避けるため。
          新しい cache を渡した前向きと数値が同じことは scripts/check_h2o_grad_checkpoint.py で確かめる。
        - 学習する LoRA の重みは checkpoint の引数（params）として渡し、勾配がそこへ流れるようにする（mlx_lm と同じ形）。
        """
        from mlx_vlm.models.base import create_attention_mask

        m = self.lm.model
        h = emb
        fa_mask = create_attention_mask(h, None)  # 1本の系列の prefill では因果マスク（cache なしと同じ）
        position_embeddings = None
        for layer in m.layers:
            if not layer.is_linear:
                if not layer.self_attn.rotary_emb.fused_apply:
                    position_embeddings = layer.self_attn.rotary_emb(h, pos)
                break
        for layer in m.layers:
            mask = None if layer.is_linear else fa_mask

            def inner(params, x, _layer=layer, _mask=mask):
                _layer.update(params)
                return _layer(x, mask=_mask, cache=None, position_ids=pos, position_embeddings=position_embeddings)

            h = mx.checkpoint(inner)(layer.trainable_parameters(), h)
        return m.norm(h)

    def label_rows(self, prep):
        W = self.embed
        key = prep["label_key"]
        owners = (W.weight, getattr(W, "scales", None), getattr(W, "biases", None))
        if not self._label_weights or any(a is not b for a, b in zip(self._label_weights, owners)):
            self._labels.clear()
            self._label_weights = owners
        enabled = self.cache_labels and not self.model.training
        if enabled and key in self._labels:
            return self._labels[key]
        tok = prep["label_tok"]
        if getattr(W, "scales", None) is not None:
            rows = mx.dequantize(W.weight[tok], W.scales[tok], W.biases[tok], group_size=W.group_size, bits=W.bits,
                                 mode=getattr(W, "mode", "affine"))
        else:
            rows = W.weight[tok]
        rows = mx.stop_gradient(rows.astype(mx.float32))
        if enabled:
            mx.eval(rows)
            if len(self._labels) >= 32:
                self._labels.pop(next(iter(self._labels)))
            self._labels[key] = rows
        return rows

    def predict(self, prep, use_vision_cache=False):
        """配られる確率（shim の順、温度つき）。評価用。画像の塔は毎回計算する（本番と同じ）。"""
        z = self.label_logits(prep, use_vision_cache=use_vision_cache)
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

    with Image.open(resolve(path)) as im:  # ファイルを開いたままにしない
        return im.convert("RGB")


def entropy(p):
    return -sum(x * math.log(x) for x in p if x > 0)
