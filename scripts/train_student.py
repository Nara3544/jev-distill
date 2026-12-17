#!/usr/bin/env python3
"""生徒モデルを教師の確率分布に合わせて LoRA 学習する（MLX、Apple Silicon）。

損失 = kl_weight * KL(教師 || 生徒) + gold_ce_weight * CE(正解, 生徒)
どちらも「選択肢ラベルだけで正規化した確率」で計算する（Jev と同じ1回読み出し）。

  python scripts/train_student.py                       # config.json の student.base（4B）
  python scripts/train_student.py --base Qwen/Qwen3.5-2B --out runs/student-2b
  python scripts/train_student.py --max-steps 20        # 動作確認だけ

途中から再開: 同じ --out で --resume を付ける。
"""
import argparse
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
from mlx.utils import tree_flatten, tree_map  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.tuner.utils import linear_to_lora_layers  # noqa: E402

from jevdistill.readout import Reader  # noqa: E402
from jevdistill.schema import read_jsonl  # noqa: E402


def pad_targets(rows, K):
    return mx.array([r + [0.0] * (K - len(r)) for r in rows], dtype=mx.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--base")
    ap.add_argument("--out")
    ap.add_argument("--train", default=os.path.join(ROOT, "data/train.jsonl"))
    ap.add_argument("--val", default=os.path.join(ROOT, "data/val.jsonl"))
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    tc = cfg["train"]
    base = args.base or cfg["student"]["base"]
    out = os.path.join(ROOT, args.out or cfg["student"]["out_dir"])
    os.makedirs(out, exist_ok=True)
    random.seed(tc["seed"])
    mx.random.seed(tc["seed"])

    model, tok = load(base)
    model.freeze()
    n_layers = tc["lora_layers"]
    if n_layers < 0:
        inner = getattr(model, "language_model", model)
        n_layers = len(inner.layers) if hasattr(inner, "layers") else len(inner.model.layers)
    lora_params = {"rank": tc["lora_rank"], "scale": tc["lora_scale"], "dropout": 0.0}
    linear_to_lora_layers(model, n_layers, lora_params)
    adapter_file = os.path.join(out, "adapters.safetensors")
    state_file = os.path.join(out, "train_state.json")
    start_step = 0
    if args.resume and os.path.exists(adapter_file):
        model.load_weights(adapter_file, strict=False)
        start_step = json.load(open(state_file)).get("step", 0)
        print("再開:", start_step)
    json.dump({"fine_tune_type": "lora", "num_layers": n_layers,
               "lora_parameters": lora_params, "base_model": base},
              open(os.path.join(out, "adapter_config.json"), "w"), indent=2)
    model.train()
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"学習するパラメータ: {n_train / 1e6:.1f}M")

    reader = Reader(model, tok, max_tokens=tc["max_tokens"])
    data = []
    for r in read_jsonl(args.train):
        e = reader.encode(r)
        if e is not None:
            data.append((e, r["target"], r.get("gold")))
    print(f"学習に使う問: {len(data)}（{tc['max_tokens']} トークン超は除外）")
    # 長さの近いものを同じバッチにして無駄なパディングを減らす
    data.sort(key=lambda d: len(d[0].ids))
    B = tc["batch_size"]
    batches = [data[i:i + B] for i in range(0, len(data), B)]
    steps_per_epoch = math.ceil(len(batches) / tc["grad_accum"])
    total = steps_per_epoch * tc["epochs"]
    if args.max_steps:
        total = min(total, args.max_steps)
    warm = max(1, int(total * tc["warmup_ratio"]))
    sched = optim.join_schedules(
        [optim.linear_schedule(1e-7, tc["lr"], warm),
         optim.cosine_decay(tc["lr"], max(1, total - warm))], [warm])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
    K = len(reader.label_ids)

    def loss_fn(model_, encs, tgt, gold, has_gold):
        reader.model = model_
        lg = reader.label_logits(encs)
        lp = Reader.masked_log_softmax(lg, [e.n_options for e in encs])
        lp_safe = mx.maximum(lp, -60.0)
        kl = mx.sum(tgt * (mx.log(mx.maximum(tgt, 1e-12)) - lp_safe), axis=-1)
        ce = -mx.sum(gold * lp_safe, axis=-1) * has_gold
        return mx.mean(tc["kl_weight"] * kl + tc["gold_ce_weight"] * ce), mx.mean(kl)

    vg = nn.value_and_grad(model, loss_fn)

    def save(step):
        mx.save_safetensors(adapter_file, dict(tree_flatten(model.trainable_parameters())))
        json.dump({"step": step}, open(state_file, "w"))

    step, t0, log_kl, tokens = start_step, time.time(), [], 0
    seen = 0  # 再開時に、もう済んだ更新を飛ばすための通し番号
    for ep in range(tc["epochs"]):
        order = list(range(len(batches)))
        random.shuffle(order)
        for gi in range(0, len(order), tc["grad_accum"]):
            if step >= total:
                break
            seen += 1
            if seen <= start_step:
                continue
            acc = None
            group = order[gi:gi + tc["grad_accum"]]
            for bi in group:
                b = batches[bi]
                encs = [d[0] for d in b]
                tgt = pad_targets([d[1] for d in b], K)
                gold = pad_targets([d[2] or [0.0] * d[0].n_options for d in b], K)
                hg = mx.array([1.0 if d[2] else 0.0 for d in b])
                (loss, kl), g = vg(model, encs, tgt, gold, hg)
                acc = g if acc is None else tree_map(lambda a, c: a + c, acc, g)
                mx.eval(acc, kl)
                log_kl.append(kl.item())
                tokens += sum(len(e.ids) for e in encs)
            acc = tree_map(lambda a: a / len(group), acc)
            opt.update(model, acc)
            mx.eval(model.parameters(), opt.state)
            step += 1
            if step % 10 == 0:
                dt = time.time() - t0
                print(f"step {step}/{total}  KL={sum(log_kl) / len(log_kl):.4f}  "
                      f"{tokens / dt:.0f} tok/s  peak={mx.get_peak_memory() / 1e9:.1f}GB", flush=True)
                log_kl, tokens, t0 = [], 0, time.time()
            if step % tc["save_every_steps"] == 0:
                save(step)
    save(step)
    print("保存:", out)


if __name__ == "__main__":
    main()
