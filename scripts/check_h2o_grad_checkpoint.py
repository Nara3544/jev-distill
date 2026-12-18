"""層ごとの再計算（H2OStudent.grad_checkpoint）が、従来の学習の前向き・逆伝播と同じ損失と勾配を出すか、メモリがどれだけ減るかを測る。
.venv-h2o。オフライン（手元の重みと教材だけ）。models/ と vendor/ には書かない。

  .venv-h2o/bin/python scripts/check_h2o_grad_checkpoint.py
結果: results/h2o-grad-checkpoint.json

安全のため:
  - 従来の経路（再計算なし）は --baseline-max トークン以下の問いだけで測る（長い問いは 24GB を超えうる）。
  - 各計算のあと MLX の peak が --abort-gb を超えたら、残りのより重い条件は測らずに止める。
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text-targets", default="150,450,620,1000", help="この長さに近い文字の問いを選ぶ（トークン）")
    ap.add_argument("--image-targets", default="500,620,1000,1650")
    ap.add_argument("--baseline-max", type=int, default=640, help="従来の経路を測る上限（トークン）")
    ap.add_argument("--abort-gb", type=float, default=19.0)
    ap.add_argument("--cache-limit-gb", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "h2o-grad-checkpoint.json"))
    a = ap.parse_args()

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from jevdistill.h2o_prompt import row_to_question  # noqa: F401
    from jevdistill.h2o_student import H2OStudent, distill_loss
    from jevdistill.memory import FootprintMeter

    mx.set_cache_limit(int(a.cache_limit_gb * (1 << 30)))
    st = H2OStudent()
    st.add_lora(rank=16, scale=2.0)
    # B=0 のままだと A の勾配が 0 になり比較が甘くなる。小さい乱数を入れる（ここだけの試験。保存しない）
    mx.random.seed(0)
    upd = []
    for k, v in tree_flatten(st.model.trainable_parameters()):
        if k.endswith("lora_b") or k.endswith(".B") or "lora_b" in k:
            upd.append((k, mx.random.normal(v.shape, scale=0.02).astype(v.dtype)))
    from mlx.utils import tree_unflatten
    st.model.update(tree_unflatten(upd))
    mx.eval(st.model.trainable_parameters())

    lic = json.load(open(os.path.join(ROOT, "licenses.json"), encoding="utf-8"))["sources"]
    text_rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "v2", "train.jsonl"), encoding="utf-8")]
    text_rows = [r for r in text_rows if r.get("target") is not None and (lic.get(r["source"]) or {}).get("tier") == "ok"]
    img_rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "screens-v3", "train.jsonl"), encoding="utf-8")]

    def pick(rows, targets, step):
        out, seen = [], set()
        for t in targets:
            best = None
            for r in rows[::step]:
                if r["id"] in seen:
                    continue
                n = st.prepare(r)["n_tokens"]
                if best is None or abs(n - t) < abs(best[0] - t):
                    best = (n, r)
                if abs(n - t) <= max(10, t // 50):
                    break
            seen.add(best[1]["id"])
            out.append(best[1])
        return out

    cases = [("text", r) for r in pick(text_rows, [int(x) for x in a.text_targets.split(",")], 7)]
    cases += [("image", dict(r, ref=[0.5] * len(r["gold"]))) for r in pick(img_rows, [int(x) for x in a.image_targets.split(",")], 1)]
    cases.sort(key=lambda kc: st.prepare(kc[1])["n_tokens"])

    st.model.train()
    holder = {}

    def loss_fn():
        p = holder["prep"]
        z = st.label_logits(p, use_vision_cache=True)
        return distill_loss(z, p, **holder["w"])[0]

    vg = nn.value_and_grad(st.model, loss_fn)
    W = {"text": {"w_teacher": 1.0, "w_gold": 0.1, "w_ref": 0.0}, "image": {"w_teacher": 0.0, "w_gold": 1.0, "w_ref": 0.5}}

    def run(prep, kind, ckpt):
        st.grad_checkpoint = ckpt
        holder["prep"], holder["w"] = prep, W[kind]
        if prep["pixel_values"] is not None:
            st._image_features(prep)  # 画像の塔は凍結。先に計算してメモリの比較から外す（学習と同じくキャッシュ）
        mx.eval(st.model.trainable_parameters())
        mx.clear_cache()
        mx.reset_peak_memory()
        meter = FootprintMeter().start()
        t0 = time.time()
        loss, g = vg()
        mx.eval(loss, g)
        dt = time.time() - t0
        mem = meter.stop()
        return float(loss.item()), dict(tree_flatten(g)), {"s": round(dt, 2), "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 2),
                                                          "footprint_gb": mem.get("phys_footprint_peak_gb")}

    res = {"cases": [], "abort_gb": a.abort_gb, "baseline_max": a.baseline_max, "cache_limit_gb": a.cache_limit_gb}
    aborted = None
    for kind, row in cases:
        prep = st.prepare(row)
        n = prep["n_tokens"]
        rec = {"kind": kind, "id": row["id"], "n_tokens": n}
        if aborted:
            rec["skipped"] = aborted
            res["cases"].append(rec)
            continue
        l1, g1, m1 = run(prep, kind, True)
        rec["checkpoint"] = {"loss": l1, **m1}
        if n <= a.baseline_max:
            l0, g0, m0 = run(prep, kind, False)
            rec["baseline"] = {"loss": l0, **m0}
            num = den = 0.0
            mad = 0.0
            for k in g0:
                d = (g1[k].astype(mx.float32) - g0[k].astype(mx.float32))
                num += float(mx.sum(d * d).item())
                den += float(mx.sum(g0[k].astype(mx.float32) ** 2).item())
                mad = max(mad, float(mx.max(mx.abs(d)).item()))
            rec["loss_abs_diff"] = abs(l1 - l0)
            rec["grad_rel_l2_diff"] = (num ** 0.5) / max(den ** 0.5, 1e-30)
            rec["grad_max_abs_diff"] = mad
            rec["grad_norm"] = den ** 0.5
            del g0
        del g1
        res["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        if max(m1["mlx_peak_gb"], rec.get("baseline", {}).get("mlx_peak_gb", 0)) > a.abort_gb:
            aborted = f"直前の peak が {a.abort_gb}GB を超えたので、より重い条件は測らない"
    st.grad_checkpoint = False
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("保存:", a.out)


if __name__ == "__main__":
    main()
