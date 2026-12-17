"""H2O-Lightning-4B（手元の MLX 8bit）を生徒にして、LoRA で蒸留する。画像の読み取りを保つ。.venv-h2o で動かす。

教材（すべて手元にあるもの。ダウンロードしない）:
  teacher … data/train.jsonl の SII 教師分布 `target`（Qwen3.8-27B 由来。Jev / Gemini Decision の出力ではない）と正解 `gold`
  replay  … data/train.jsonl から別に取った問いに、元の H2O 自身の確率（ref）を付けたもの。元の振る舞いから離れすぎないための錨
  image   … data/screens/train.jsonl（画像の対照ペア、正解は作り方から決まる）。正解と元の H2O の確率（ref）の両方に合わせる
  dev     … train.jsonl の取り置き（教師分布つき）と screens/train の取り置きペア。best を選ぶのに使う。
            評価（scripts/eval_h2o_student.py）の val / val_kl / jeval / screens/eval は学習にも best 選びにも使わない。

損失（1問ずつ。配られる確率 softmax(z/T) に対して）:
  teacher: KL(target || p) + gold_ce * CE(gold)
  replay : ref_w * KL(ref || p)
  image  : img_gold * CE(gold) + img_ref * KL(ref || p)

保存（再開できる）: runs/h2o-student/<name>/
  ckpt/  … adapters, optimizer, progress.json（--save-every ごと）。--resume で続きから
  best/  … dev の点が良く、画像の dev が基準より落ちていないときだけ更新
  final/ … 最後のステップ
  ref_cache.jsonl … 元の H2O の確率（再開時は読み直すだけ）
ログ: logs/h2o-<name>.jsonl
models/ と vendor/ には何も書かない。

例:
  .venv-h2o/bin/python scripts/train_h2o_student.py --name smoke --steps 4 --grad-accum 2 --replay-n 4 --dev-text-n 4 --dev-image-pairs 2 --eval-every 4
  .venv-h2o/bin/python scripts/train_h2o_student.py --name s1 --steps 1500          # 本番（長時間。了承を得てから）
  .venv-h2o/bin/python scripts/train_h2o_student.py --name s1 --steps 1500 --resume # 中断したら続きから
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def parse_mix(s):
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items() if v > 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "h2o-lightning-4b-8bit"))
    ap.add_argument("--train", default=os.path.join(ROOT, "data", "train.jsonl"))
    ap.add_argument("--screens", default=os.path.join(ROOT, "data", "screens", "train.jsonl"))
    ap.add_argument("--sources", default=None, help="teacher に使う元データ（カンマ区切り）。省略で全部。"
                    "基準評価で SII 教師が H2O より強い元データだけに絞るのに使う")
    ap.add_argument("--mix", default="teacher=0.6,replay=0.2,image=0.2")
    ap.add_argument("--steps", type=int, default=1500, help="最適化の回数（1回 = grad-accum 問）")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--lora-layers", default=None, help="LoRA を入れる層（例 '16-31'）。省略で全32層")
    ap.add_argument("--max-tokens", type=int, default=1024, help="これより長い問いは学習に使わない")
    ap.add_argument("--gold-ce", type=float, default=0.1)
    ap.add_argument("--ref-w", type=float, default=1.0)
    ap.add_argument("--img-gold", type=float, default=1.0)
    ap.add_argument("--img-ref", type=float, default=0.5)
    ap.add_argument("--replay-n", type=int, default=1500)
    ap.add_argument("--dev-text-n", type=int, default=200)
    ap.add_argument("--dev-image-pairs", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--vision-cache", type=int, default=256, help="画像特徴キャッシュの最大件数（0=無効）")
    ap.add_argument("--vision-cache-mib", type=int, default=256, help="画像特徴の論理バイト予算（MiB、0=無効）")
    ap.add_argument("--cache-reference-vision", action="store_true",
                    help="一巡のみの参照生成でも画像特徴を保存する（既定は保存しない）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.vision_cache < 0 or a.vision_cache_mib < 0:
        ap.error("画像特徴キャッシュの上限は負にできない")

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map, tree_unflatten

    from jevdistill import h2o_eval
    from jevdistill.h2o_prompt import permute, row_to_question
    from jevdistill.h2o_student import LORA_KEYS_DEFAULT, H2OStudent, distill_loss
    from jevdistill.memory import FootprintMeter

    out_dir = os.path.join(ROOT, "runs", "h2o-student", a.name)
    ckpt = os.path.join(out_dir, "ckpt")
    if os.path.exists(os.path.join(ckpt, "progress.json")) and not a.resume:
        sys.exit(f"{ckpt} に途中の保存がある。続けるなら --resume、やり直すなら別の --name")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(ROOT, "logs", f"h2o-{a.name}.jsonl")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    run_cfg = {k: v for k, v in vars(a).items() if k != "resume"}
    if not a.resume:
        json.dump(run_cfg, open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def log(**kw):
        kw["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw, ensure_ascii=False) + "\n")
        print(json.dumps(kw, ensure_ascii=False)[:400], flush=True)

    # ---------------------------------------------------------------- 教材の分け方（seed で決まる。再開しても同じ）
    rng = random.Random(a.seed)
    rows = read_jsonl(a.train)
    rng.shuffle(rows)
    sources = set(a.sources.split(",")) if a.sources else None
    dev_text = [r for r in rows if r.get("target") is not None][: a.dev_text_n]
    used = {r["id"] for r in dev_text}
    rest = [r for r in rows if r["id"] not in used]
    replay = [dict(r, target=None, gold=None) for r in rest[: a.replay_n]]
    used |= {r["id"] for r in replay}
    teacher = [r for r in rest if r["id"] not in used and r.get("target") is not None
               and (sources is None or r.get("source") in sources)]
    screens = read_jsonl(a.screens) if os.path.exists(a.screens) else []
    pair_ids = sorted({r["pair_id"] for r in screens})
    random.Random(a.seed + 1).shuffle(pair_ids)
    dev_pairs = set(pair_ids[: a.dev_image_pairs])
    dev_image = [r for r in screens if r["pair_id"] in dev_pairs]
    image = [r for r in screens if r["pair_id"] not in dev_pairs]
    mix = parse_mix(a.mix)
    pools = {"teacher": teacher, "replay": replay, "image": image}
    for k in list(mix):
        if not pools.get(k):
            mix.pop(k)
    if not mix:
        sys.exit("使える教材がない")
    tot = sum(mix.values())
    mix = {k: v / tot for k, v in mix.items()}
    log(kind="data", teacher=len(teacher), replay=len(replay), image=len(image), dev_text=len(dev_text),
        dev_image=len(dev_image), mix=mix, sources=sorted(sources) if sources else "all")

    # ---------------------------------------------------------------- モデル
    st = H2OStudent(a.model, vision_cache_entries=a.vision_cache, vision_cache_bytes=a.vision_cache_mib * 1024**2)
    layers = None
    if a.lora_layers:
        lo, hi = (int(x) for x in a.lora_layers.split("-"))
        layers = list(range(lo, hi + 1))
    n_mod = st.add_lora(rank=a.rank, scale=a.scale, keys=LORA_KEYS_DEFAULT, layers=layers)
    log(kind="model", lora_modules=n_mod, trainable=st.trainable_count(), load_s=round(st.load_seconds, 1))

    # ---------------------------------------------------------------- 元の H2O の確率（ref）。LoRA の B は 0 なので、今のモデル = 元の H2O
    ref_path = os.path.join(out_dir, "ref_cache.jsonl")
    ref = {}
    if os.path.exists(ref_path):
        for r in read_jsonl(ref_path):
            ref[r["id"]] = r["ref"]
    need = [r for r in replay + image if r["id"] not in ref]
    if need:
        if a.resume and os.path.exists(os.path.join(ckpt, "progress.json")):
            sys.exit("再開なのに ref_cache が足りない（LoRA が学習済みなので元の H2O の確率を作り直せない）")
        st.model.eval()
        t0 = time.time()
        ref_meter = FootprintMeter().start()
        with open(ref_path, "a", encoding="utf-8") as f:
            for i, r in enumerate(need):
                prep = st.prepare(r, cache_vision=a.cache_reference_vision)
                if prep["n_tokens"] > a.max_tokens:
                    continue
                p = st.predict(prep, use_vision_cache=True)  # shim の順
                ref[r["id"]] = p
                f.write(json.dumps({"id": r["id"], "ref": p}) + "\n")
                if (i + 1) % 200 == 0:
                    log(kind="ref", done=i + 1, total=len(need), s=round(time.time() - t0))
        log(kind="ref", done=len(need), s=round(time.time() - t0), memory=ref_meter.stop(),
            vision_cache=st.vision_cache_stats())
        st.reset_vision_cache()

    def with_ref(r):
        """ref は shim の順で持っている。prepare は row の順 → shim の順に並べ替えるので、row の順に戻して渡す。"""
        if r["id"] not in ref:
            return None
        if "q" in r:
            return dict(r, ref=ref[r["id"]])
        _q, perm = row_to_question(r)
        back = [0.0] * len(perm)
        for i, j in enumerate(perm):
            back[j] = ref[r["id"]][i]
        return dict(r, ref=back)

    # ---------------------------------------------------------------- dev 評価
    def dev_eval():
        st.model.eval()
        t0 = time.time()
        rt = h2o_eval.run(st, dev_text, max_tokens=a.max_tokens)
        ri = h2o_eval.run(st, dev_image, max_tokens=None)
        stt, sti = h2o_eval.summarize(rt), h2o_eval.summarize_images(ri)["image"] if ri else {}
        st.model.train()
        return {"text_kl": stt.get("teacher_kl"), "text_acc": stt.get("acc"), "text_ece": stt.get("ece"),
                "img_acc": sti.get("acc"), "img_pair_acc": sti.get("pair_acc"), "img_nll": sti.get("nll"),
                "img_ece": sti.get("ece"), "seconds": round(time.time() - t0, 1)}

    # ---------------------------------------------------------------- 最適化
    sched = optim.join_schedules([optim.linear_schedule(1e-7, a.lr, max(1, a.warmup)),
                                  optim.cosine_decay(a.lr, max(1, a.steps - a.warmup), a.lr * 0.1)], [max(1, a.warmup)])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
    step0, best, base_dev = 0, None, None
    if a.resume and os.path.exists(os.path.join(ckpt, "progress.json")):
        prog = json.load(open(os.path.join(ckpt, "progress.json"), encoding="utf-8"))
        st.model.load_weights(os.path.join(ckpt, "adapters.safetensors"), strict=False)
        opt.init(st.model.trainable_parameters())
        opt.state = tree_unflatten(list(mx.load(os.path.join(ckpt, "optimizer.safetensors")).items()))
        step0, best, base_dev = prog["step"], prog.get("best"), prog.get("base_dev")
        log(kind="resume", step=step0, best=best)
    if base_dev is None:
        base_dev = dev_eval()
        log(kind="dev", step=0, base=True, **base_dev)

    st.model.train()
    holder = {}

    def loss_fn():
        p = holder["prep"]
        z = st.label_logits(p, use_vision_cache=True)
        return distill_loss(z, p, **holder["w"])[0]

    vg = nn.value_and_grad(st.model, loss_fn)
    weights = {"teacher": {"w_teacher": 1.0, "w_gold": a.gold_ce, "w_ref": 0.0},
               "replay": {"w_teacher": 0.0, "w_gold": 0.0, "w_ref": a.ref_w},
               "image": {"w_teacher": 0.0, "w_gold": a.img_gold, "w_ref": a.img_ref}}

    # 取り出し順は seed とステップから決める（再開しても同じ並び）
    kinds, probs = list(mix), [mix[k] for k in mix]
    order = {k: list(range(len(pools[k]))) for k in kinds}
    for k in kinds:
        random.Random(f"{a.seed}-{k}").shuffle(order[k])

    def draw(step, j):
        r = random.Random(f"{a.seed}-{step}-{j}")
        k = r.choices(kinds, probs)[0]
        idx = r.randrange(len(pools[k]))
        return k, pools[k][order[k][idx]]

    def save(dirname, step, extra=None):
        d = os.path.join(out_dir, dirname)
        st.save_adapters(d, {"step": step, "run_config": run_cfg, **(extra or {})})
        if dirname == "ckpt":
            mx.save_safetensors(os.path.join(d, "optimizer.safetensors"), dict(tree_flatten(opt.state)))
            json.dump({"step": step, "best": best, "base_dev": base_dev}, open(os.path.join(d, "progress.json"), "w"), indent=1)

    meter = FootprintMeter().start()
    t_last, acc_loss, acc_n, acc_tok, by_kind = time.time(), 0.0, 0, 0, {}
    for step in range(step0 + 1, a.steps + 1):
        grads, n = None, 0
        j = 0
        while n < a.grad_accum and j < a.grad_accum * 4:
            kind, row = draw(step, j)
            j += 1
            if kind in ("replay", "image"):
                row = with_ref(row)
                if row is None:
                    continue
            prep = st.prepare(row, cache_vision=True)
            if prep["n_tokens"] > a.max_tokens:
                continue
            holder["prep"], holder["w"] = prep, weights[kind]
            loss, g = vg()
            mx.eval(loss, g)
            grads = g if grads is None else tree_map(lambda x, y: x + y, grads, g)
            n += 1
            lv = float(loss.item())
            acc_loss += lv
            acc_n += 1
            acc_tok += prep["n_tokens"]
            by_kind.setdefault(kind, []).append(lv)
        if not n:
            continue
        grads = tree_map(lambda x: x / n, grads)
        grads, gnorm = optim.clip_grad_norm(grads, a.clip)
        opt.update(st.model, grads)
        mx.eval(st.model.trainable_parameters(), opt.state)
        if not math.isfinite(acc_loss):
            save("ckpt", step - 1)
            sys.exit(f"step {step}: 損失が有限でない。ckpt を確かめる")
        if step % 10 == 0 or step == step0 + 1 or step == a.steps:
            now = time.time()
            mem = meter.stop()
            log(kind="step", step=step, total=a.steps, loss=acc_loss / max(acc_n, 1),
                by_kind={k: sum(v) / len(v) for k, v in by_kind.items()}, grad_norm=float(gnorm.item()),
                lr=float(sched(opt.step).item()) if hasattr(opt, "step") else None,
                s_per_step=round((now - t_last) / (10 if step % 10 == 0 else 1), 2), tokens=acc_tok,
                footprint_gb=mem.get("phys_footprint_peak_gb"), memory_scope=mem.get("phys_footprint_peak_scope"),
                mlx_peak_gb=round(mx.get_peak_memory() / 1e9, 2), vision_cache=st.vision_cache_stats())
            meter = FootprintMeter().start()
            t_last, acc_loss, acc_n, acc_tok, by_kind = now, 0.0, 0, 0, {}
        if step % a.eval_every == 0 or step == a.steps:
            d = dev_eval()
            img_ok = (d["img_acc"] is None or base_dev["img_acc"] is None
                      or (d["img_acc"] >= base_dev["img_acc"] - 0.02 and d["img_nll"] <= base_dev["img_nll"] + 0.05))
            score = (d["text_kl"] or 0.0) + (d["img_nll"] or 0.0)
            improved = img_ok and (best is None or score < best["score"])
            if improved:
                best = {"step": step, "score": score, **d}
                save("best", step, {"dev": d, "base_dev": base_dev})
            log(kind="dev", step=step, img_ok=img_ok, best=improved, **d)
        if step % a.save_every == 0 or step == a.steps:
            save("ckpt", step)
    save("final", a.steps, {"best": best, "base_dev": base_dev})
    log(kind="done", step=a.steps, best=best, vision_cache=st.vision_cache_stats())


if __name__ == "__main__":
    main()
