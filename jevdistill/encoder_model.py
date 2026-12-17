"""エンコーダ型の意思決定モデル本体（PyTorch。Mac では MPS で動く）。

構成: 事前学習済みエンコーダ（mmBERT など、生成しないモデル）
      + 判断ヘッド（目印位置の隠れ状態 → 選択肢どうしを見比べる小さな層 → 点数）
"""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn as nn

from .encoder_inputs import build_encoder_inputs

TYPES = ["choice", "noul", "score"]


class DecisionHead(nn.Module):
    def __init__(self, d: int, n_layers: int = 1, n_heads: int = 8):
        super().__init__()
        self.type_emb = nn.Embedding(len(TYPES), d)
        layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, n_layers)  # 選択肢どうしを見比べる
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)

    def forward(self, h_opts, opt_mask, type_ids):
        x = h_opts + self.type_emb(type_ids)[:, None, :]
        x = self.mix(x, src_key_padding_mask=~opt_mask)
        return self.out(self.norm(x)).squeeze(-1)


class DecisionEncoder(nn.Module):
    def __init__(self, backbone, n_head_layers: int = 1):
        super().__init__()
        self.backbone = backbone
        d = backbone.config.hidden_size
        n_heads = 8 if d % 8 == 0 else 4
        self.head = DecisionHead(d, n_head_layers, n_heads)

    def forward(self, input_ids, attention_mask, marker_idx, opt_mask, type_ids):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        b = torch.arange(h.size(0), device=h.device)[:, None]
        h_opts = h[b, marker_idx]                          # (B, K, D)
        logits = self.head(h_opts, opt_mask, type_ids)     # (B, K)
        return logits.masked_fill(~opt_mask, -1e4)


def collate(items, pad_id, device):
    """items: build_encoder_inputs の結果に type を足したもの。"""
    B = len(items)
    L = max(len(it["input_ids"]) for it in items)
    K = max(it["n_options"] for it in items)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    mk = torch.zeros((B, K), dtype=torch.long)
    om = torch.zeros((B, K), dtype=torch.bool)
    ty = torch.tensor([TYPES.index(it["type"]) for it in items], dtype=torch.long)
    for i, it in enumerate(items):
        n = len(it["input_ids"])
        ids[i, :n] = torch.tensor(it["input_ids"])
        att[i, :n] = 1
        k = it["n_options"]
        mk[i, :k] = torch.tensor(it["markers"])
        om[i, :k] = True
    return [t.to(device) for t in (ids, att, mk, om, ty)]


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save(model: DecisionEncoder, tok, out_dir: str, meta: dict):
    os.makedirs(out_dir, exist_ok=True)
    model.backbone.save_pretrained(os.path.join(out_dir, "backbone"))
    tok.save_pretrained(os.path.join(out_dir, "backbone"))
    torch.save(model.head.state_dict(), os.path.join(out_dir, "head.pt"))
    json.dump(meta, open(os.path.join(out_dir, "decision_config.json"), "w"), indent=2)


def build(backbone_name_or_path: str, n_head_layers: int = 1):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(backbone_name_or_path)
    bb = AutoModel.from_pretrained(backbone_name_or_path)
    return DecisionEncoder(bb, n_head_layers), tok


def load(out_dir: str, device=None):
    meta = json.load(open(os.path.join(out_dir, "decision_config.json")))
    model, tok = build(os.path.join(out_dir, "backbone"), meta.get("head_layers", 1))
    model.head.load_state_dict(torch.load(os.path.join(out_dir, "head.pt"), map_location="cpu"))
    device = device or pick_device()
    return model.to(device).eval(), tok, meta, device


class EncoderPredictor:
    """evaluate.py と serve.py から使う推論口。predict の返り値は LLM 方式と同じ形。"""

    def __init__(self, out_dir: str, device=None):
        self.model, self.tok, self.meta, self.device = load(out_dir, device)
        self.max_len = self.meta.get("max_len", 2048)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0

    @torch.no_grad()
    def predict(self, recs):
        enc = []
        for r in recs:
            e = build_encoder_inputs(r, self.tok, self.max_len)
            if e is not None:
                e["type"] = r["type"]
            enc.append(e)
        keep = [i for i, e in enumerate(enc) if e is not None]
        out = [None] * len(recs)
        if not keep:
            return out
        batch = collate([enc[i] for i in keep], self.pad_id, self.device)
        lp = torch.log_softmax(self.model(*batch).float(), dim=-1).cpu().tolist()
        for j, i in enumerate(keep):
            row = lp[j][: enc[i]["n_options"]]
            out[i] = {"logprobs": row, "probs": [math.exp(v) for v in row]}
        return out
