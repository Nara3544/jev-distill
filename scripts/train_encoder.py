#!/usr/bin/env python3
"""【本命】LLM ではないエンコーダ型の意思決定モデルに、教師の確率分布を写す（PyTorch、Mac は MPS）。

損失 = kl_weight * KL(教師 || 生徒) + gold_ce_weight * CE(正解, 生徒)   （1問ずつ同じ重み）

  python scripts/train_encoder.py --max-steps 20 --out runs/trial-base --trial   # 試験（最長のバッチを先に流す）
  python scripts/train_encoder.py                                                # 本番（mmBERT-base、config の epochs 周）
  python scripts/train_encoder.py --resume                                       # 止まったところから再開

2026-12-17 の変更（backup/2026-12-17-before-distill-run/ に元の版）:
  - バッチは「トークン数の上限」で組み、1回の更新に rows_per_step 問ほどを集める（長さで重みが偏らない）
  - out/ckpt/ に再開用のチェックポイント（重み・最適化の状態・進み具合・乱数）を save_every_steps ごとに置く
  - eval_every_steps ごとに val（正解つき）と val_kl（教師分布つき、train から取り分け）で測り、
    val の NLL が最良の版を out/best/ に置く。JEVal はここでは使わない
  - 進捗を logs/<run>.jsonl に書く（損失・速さ・メモリ・空き容量）
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from jevdistill.encoder_inputs import build_encoder_inputs  # noqa: E402
from jevdistill.encoder_model import build, collate, pick_device, save  # noqa: E402
from jevdistill.memory import _INTERVAL_MAX, _LIFETIME_MAX, _PHYS_FOOTPRINT, _rusage, reset_interval  # noqa: E402
from jevdistill.schema import read_jsonl  # noqa: E402


def pad(rows, K):
    return torch.tensor([r + [0.0] * (K - len(r)) for r in rows], dtype=torch.float32)


def encode(path, tok, max_len, need):
    data, cut, skipped = [], 0, 0
    for r in read_jsonl(path):
        if r.get(need) is None:
            skipped += 1
            continue
        e = build_encoder_inputs(r, tok, max_len)
        if e is None:
            skipped += 1
            continue
        cut += e["truncated"]
        e["type"] = r["type"]
        data.append({"enc": e, "target": r.get("target"), "gold": r.get("gold"), "source": r.get("source")})
    return data, cut, skipped


def make_batches(data, max_tokens, max_rows):
    """長さ順に並べ、(行数 × 最長の長さ) が max_tokens を超えないように切る。"""
    idx = sorted(range(len(data)), key=lambda i: len(data[i]["enc"]["input_ids"]))
    batches, cur, cur_max = [], [], 0
    for i in idx:
        L = len(data[i]["enc"]["input_ids"])
        m = max(cur_max, L)
        if cur and (m * (len(cur) + 1) > max_tokens or len(cur) >= max_rows):
            batches.append(cur)
            cur, m = [], L
        cur.append(i)
        cur_max = m
    if cur:
        batches.append(cur)
    return batches


def group_steps(batches, order, rows_per_step):
    """並べた batch を、1回の更新あたり rows_per_step 問以上になるようにまとめる。"""
    steps, cur, n = [], [], 0
    for bi in order:
        cur.append(bi)
        n += len(batches[bi])
        if n >= rows_per_step:
            steps.append(cur)
            cur, n = [], 0
    if cur:
        steps.append(cur)
    return steps


def mem_now(device):
    out = {}
    try:
        v = _rusage()
        out.update(footprint_gb=round(v[_PHYS_FOOTPRINT] / 1e9, 3), footprint_interval_max_gb=round(v[_INTERVAL_MAX] / 1e9, 3),
                   footprint_lifetime_max_gb=round(v[_LIFETIME_MAX] / 1e9, 3))
    except Exception as e:  # noqa: BLE001
        out["mem_error"] = str(e)
    if device.type == "mps":
        out["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 3)
    return out


def disk_free_gb(path):
    return round(shutil.disk_usage(path).free / 1e9, 1)


def loss_terms(model, items, device, pad_id, kl_w, ce_w, autocast):
    K = max(d["enc"]["n_options"] for d in items)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast):
        logits = model(*collate([d["enc"] for d in items], pad_id, device))
    lp = torch.log_softmax(logits.float(), dim=-1)
    tgt = pad([d["target"] for d in items], K).to(device)
    gold = pad([d["gold"] or [0.0] * d["enc"]["n_options"] for d in items], K).to(device)
    hg = torch.tensor([1.0 if d["gold"] else 0.0 for d in items], device=device)
    kl = (tgt * (torch.log(tgt.clamp_min(1e-12)) - lp)).sum(-1)
    ce = -(gold * lp).sum(-1) * hg
    return kl, ce, kl_w * kl + ce_w * ce


@torch.no_grad()
def evaluate_sets(model, sets, device, pad_id, max_tokens, max_rows, autocast):
    """val: 正解との acc / NLL / Brier、val_kl: 教師との KL と一致率。"""
    model.eval()
    res = {}
    for name, data in sets.items():
        if not data:
            continue
        n, acc, nll, brier, kl, agree, t0 = 0, 0.0, 0.0, 0.0, 0.0, 0.0, time.time()
        for b in make_batches(data, max_tokens, max_rows):
            items = [data[i] for i in b]
            K = max(d["enc"]["n_options"] for d in items)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast):
                logits = model(*collate([d["enc"] for d in items], pad_id, device))
            lp = torch.log_softmax(logits.float(), dim=-1).cpu()
            for j, d in enumerate(items):
                row = lp[j, : d["enc"]["n_options"]]
                p = row.exp()
                if d["gold"]:
                    g = torch.tensor(d["gold"])
                    gi = int(g.argmax())
                    acc += float(int(p.argmax()) == gi)
                    nll += float(-row[gi])
                    oh = torch.zeros_like(p)
                    oh[gi] = 1
                    brier += float(((p - oh) ** 2).sum())
                if d["target"]:
                    t = torch.tensor(d["target"])
                    kl += float((t * (t.clamp_min(1e-12).log() - row)).sum())
                    agree += float(int(p.argmax()) == int(t.argmax()))
                n += 1
        out = {"n": n, "seconds": round(time.time() - t0, 1)}
        if name == "val":
            out.update(acc=acc / n, nll=nll / n, brier=brier / n)
        else:
            out.update(kl=kl / n, teacher_agree=agree / n, acc=acc / n, nll=nll / n)
        res[name] = out
    model.train()
    return res


def atomic_save_ckpt(model, tok, opt, sched, state, out):
    tmp = os.path.join(out, "ckpt.tmp")
    final = os.path.join(out, "ckpt")
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    save(model, tok, tmp, state["meta"])
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict()}, os.path.join(tmp, "optim.pt"))
    json.dump({k: v for k, v in state.items() if k != "meta"}, open(os.path.join(tmp, "progress.json"), "w"), indent=2)
    old = os.path.join(out, "ckpt.old")
    if os.path.exists(final):
        if os.path.exists(old):
            shutil.rmtree(old)
        os.rename(final, old)
    os.rename(tmp, final)
    if os.path.exists(old):
        shutil.rmtree(old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--backbone")
    ap.add_argument("--out")
    ap.add_argument("--train", default=os.path.join(ROOT, "data/train.jsonl"))
    ap.add_argument("--val", default=os.path.join(ROOT, "data/val.jsonl"))
    ap.add_argument("--val-kl", default=os.path.join(ROOT, "data/val_kl.jsonl"))
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--trial", action="store_true", help="最長のバッチから先に流してメモリの最大を見る")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-len", type=int)
    ap.add_argument("--max-tokens", type=int, help="1バッチのトークン数の上限（行数×最長）")
    ap.add_argument("--rows-per-step", type=int)
    ap.add_argument("--epochs", type=float)
    ap.add_argument("--bf16", action="store_true", help="MPS の bfloat16 autocast")
    ap.add_argument("--grad-ckpt", action="store_true", help="勾配チェックポイント（メモリを減らし遅くなる）")
    ap.add_argument("--eval-every", type=int)
    ap.add_argument("--log", help="進捗ログ（JSONL）")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    ec = dict(cfg["encoder"])
    for k, v in (("max_len", args.max_len), ("max_tokens", args.max_tokens), ("rows_per_step", args.rows_per_step),
                 ("epochs", args.epochs), ("eval_every_steps", args.eval_every)):
        if v is not None:
            ec[k] = v
    ec.setdefault("max_tokens", ec["batch_size"] * ec["max_len"])
    ec.setdefault("rows_per_step", ec["batch_size"] * ec["grad_accum"])
    ec.setdefault("max_rows_per_batch", 64)
    ec.setdefault("eval_every_steps", 150)
    ec["bf16"] = bool(args.bf16 or ec.get("bf16"))
    ec["grad_ckpt"] = bool(args.grad_ckpt or ec.get("grad_ckpt"))
    name = args.backbone or ec["backbone"]
    out = os.path.join(ROOT, args.out or ec["out_dir"])
    os.makedirs(out, exist_ok=True)
    run = os.path.basename(out.rstrip("/"))
    log_path = args.log or os.path.join(ROOT, "logs", f"{run}.jsonl")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logf = open(log_path, "a")

    def log(kind, **kw):
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, **kw}
        logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logf.flush()
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    seed = ec["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    device = pick_device()
    reset_interval()

    resume_dir = os.path.join(out, "ckpt")
    progress = None
    if args.resume:
        if not os.path.exists(os.path.join(resume_dir, "progress.json")):
            sys.exit(f"再開用のチェックポイントがない: {resume_dir}")
        progress = json.load(open(os.path.join(resume_dir, "progress.json")))
        model, tok = build(os.path.join(resume_dir, "backbone"), ec["head_layers"])
        model.head.load_state_dict(torch.load(os.path.join(resume_dir, "head.pt"), map_location="cpu"))
    else:
        model, tok = build(name, ec["head_layers"])
    if ec["grad_ckpt"]:
        model.backbone.gradient_checkpointing_enable()
    model.to(device).train()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    t_enc = time.time()
    data, cut, skipped = encode(args.train, tok, ec["max_len"], "target")
    val, vcut, _ = encode(args.val, tok, ec["max_len"], "gold") if os.path.exists(args.val) else ([], 0, 0)
    val = [d for d in val if d["enc"]["type"] != "score"]
    val_kl, _, _ = encode(args.val_kl, tok, ec["max_len"], "target") if os.path.exists(args.val_kl) else ([], 0, 0)
    lens = sorted(len(d["enc"]["input_ids"]) for d in data)
    batches = make_batches(data, ec["max_tokens"], ec["max_rows_per_batch"])
    epochs = ec["epochs"]

    def epoch_steps(ep):
        order = list(range(len(batches)))
        random.Random(seed * 1000 + ep).shuffle(order)
        return group_steps(batches, order, ec["rows_per_step"])

    per_epoch = len(epoch_steps(0))
    total = int(math.ceil(per_epoch * epochs))
    if args.max_steps:
        total = min(total, args.max_steps)
    log("setup", device=str(device), backbone=name, out=out, resume=bool(progress), train_rows=len(data),
        truncated=cut, skipped=skipped, val_rows=len(val), val_kl_rows=len(val_kl),
        tokens_p50=lens[len(lens) // 2], tokens_p90=lens[int(0.9 * len(lens))], tokens_max=lens[-1],
        n_batches=len(batches), steps_per_epoch=per_epoch, total_steps=total, encode_seconds=round(time.time() - t_enc, 1),
        config={k: v for k, v in ec.items() if not k.startswith("_")}, torch=torch.__version__,
        disk_free_gb=disk_free_gb(ROOT))
    json.dump({"config": ec, "backbone": name, "train": args.train, "total_steps": total,
               "steps_per_epoch": per_epoch, "torch": torch.__version__, "device": str(device),
               "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "resume": bool(progress)},
              open(os.path.join(out, "run_config.json"), "w"), indent=2, ensure_ascii=False)

    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": ec["lr_backbone"]},
        {"params": model.head.parameters(), "lr": ec["lr_head"]}], weight_decay=0.01)
    warm = max(1, int(total * ec["warmup_ratio"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    step, best = 0, float("inf")
    if progress:
        st = torch.load(os.path.join(resume_dir, "optim.pt"), map_location="cpu")
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, best = progress["step"], progress.get("best_val_nll", float("inf"))
        torch.manual_seed(seed + step)
        log("resumed", step=step, best_val_nll=best)

    meta = {"backbone": name, "head_layers": ec["head_layers"], "max_len": ec["max_len"]}
    plan = []
    for ep in range(int(math.ceil(epochs))):
        plan += [(ep, s) for s in epoch_steps(ep)]
    plan = plan[:total]
    if args.trial:
        # 試験: 最長のバッチ（トークン数が上限に近いもの）を先に流す
        longest = sorted(range(len(batches)), key=lambda b: -max(len(data[i]["enc"]["input_ids"]) for i in batches[b]))
        trial = group_steps(batches, longest[: len(batches)], ec["rows_per_step"])[:5]
        plan = [(0, s) for s in trial] + plan[: max(0, total - len(trial))]

    win = {"kl": [], "ce": [], "rows": 0, "tok": 0, "t": time.time()}
    t_start = time.time()
    step_times = []
    while step < total:
        ep, group = plan[step]
        ts = time.time()
        n_rows = sum(len(batches[b]) for b in group)
        opt.zero_grad(set_to_none=True)
        for b in group:
            items = [data[i] for i in batches[b]]
            kl, ce, loss = loss_terms(model, items, device, pad_id, ec["kl_weight"], ec["gold_ce_weight"], ec["bf16"])
            (loss.sum() / n_rows).backward()
            win["kl"] += kl.detach().cpu().tolist()
            win["ce"] += ce.detach().cpu().tolist()
            win["tok"] += sum(len(d["enc"]["input_ids"]) for d in items)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            log("nonfinite_grad", step=step, grad_norm=float(gn))
            opt.zero_grad(set_to_none=True)
        else:
            opt.step()
        sched.step()
        step += 1
        win["rows"] += n_rows
        if device.type == "mps":
            torch.mps.synchronize()
        step_times.append(time.time() - ts)
        log_every = 1 if args.max_steps and args.max_steps <= 50 else 10
        if step % log_every == 0 or step == total:
            dt = time.time() - win["t"]
            elapsed = time.time() - t_start
            rate = elapsed / max(1, len(step_times))
            log("step", step=step, total=total, epoch=ep, kl=sum(win["kl"]) / len(win["kl"]),
                ce=sum(win["ce"]) / len(win["ce"]), lr=sched.get_last_lr()[0], grad_norm=round(float(gn), 3),
                rows_per_s=round(win["rows"] / dt, 2), tokens_per_s=round(win["tok"] / dt), s_per_step=round(dt / log_every, 2),
                eta_min=round(rate * (total - step) / 60, 1), disk_free_gb=disk_free_gb(ROOT), **mem_now(device))
            win = {"kl": [], "ce": [], "rows": 0, "tok": 0, "t": time.time()}
        do_eval = (step % ec["eval_every_steps"] == 0 or step == total) and not args.trial
        if do_eval and (val or val_kl):
            r = evaluate_sets(model, {"val": val, "val_kl": val_kl}, device, pad_id, ec["max_tokens"],
                              ec["max_rows_per_batch"], ec["bf16"])
            is_best = "val" in r and r["val"]["nll"] < best
            if is_best:
                best = r["val"]["nll"]
                save(model, tok, os.path.join(out, "best"), {**meta, "step": step, "val": r.get("val"),
                                                            "val_kl": r.get("val_kl")})
            log("eval", step=step, best=is_best, **r)
            if device.type == "mps":
                torch.mps.empty_cache()  # 評価で膨らんだ MPS のキャッシュを返す（本番1回目で 16GB まで増えたため）
            win["t"] = time.time()
        if step % ec["save_every_steps"] == 0 and step < total:
            atomic_save_ckpt(model, tok, opt, sched, {"step": step, "best_val_nll": best, "meta": {**meta, "step": step}}, out)
            log("checkpoint", step=step, path=os.path.join(out, "ckpt"), disk_free_gb=disk_free_gb(ROOT))
            win["t"] = time.time()
    save(model, tok, os.path.join(out, "final"), {**meta, "step": step})
    st_sorted = sorted(step_times)
    log("done", step=step, minutes=round((time.time() - t_start) / 60, 1), best_val_nll=best,
        s_per_step_p50=round(st_sorted[len(st_sorted) // 2], 2), s_per_step_max=round(st_sorted[-1], 2),
        out=out, **mem_now(device))


if __name__ == "__main__":
    main()
