"""生徒の読み出し（jevdistill/h2o_student.py）が、本番の HTTP サーバー（facade + shim）と同じ確率を出すかを確かめる。.venv-h2o。

比べる相手: results/http-bench-h2o-8bit-oneway.json（本番で測ったときの日本語15問と画像1枚の答え）。サーバーは起動しない。
あわせて、学習時の計算（model.train(): Gated DeltaNet の chunked 版）と推論時の計算（Metal カーネル）の差も見る。

    .venv-h2o/bin/python scripts/check_h2o_parity.py
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.dont_write_bytecode = True


def main():
    import mlx.core as mx

    from clef_bench import IMAGE_QUESTIONS, make_test_image
    from http_bench import JA_ITEMS
    from jevdistill.h2o_student import H2OStudent

    served = json.load(open(os.path.join(ROOT, "results", "http-bench-h2o-8bit-oneway.json"), encoding="utf-8"))
    st = H2OStudent()
    print(f"load {st.load_seconds:.1f}s")
    out = {"ja": [], "image": [], "train_vs_eval": []}

    def probs_of(ans, names):
        if ans["type"] == "noul":
            return [ans["noul"], 1 - ans["noul"]]
        return [ans["probabilities"][str(n)] for n in names]

    worst = 0.0
    items = {it["item"]: it for it in served["japanese"]["items"]}
    for name, state, q, _gold in JA_ITEMS:
        prep = st.prepare({"state": state, "q": q})
        p = st.predict(prep)
        ref = probs_of(items[name]["answer"], prep["names"])
        d = max(abs(a - b) for a, b in zip(p, ref))
        worst = max(worst, d)
        out["ja"].append({"item": name, "max_abs_diff": d})
    print(f"日本語15問: 本番との差の最大 {worst:.4f}")

    img_path = os.path.join(ROOT, "runs", "h2o-eval-cache", "bench_test_image.png")
    os.makedirs(os.path.dirname(img_path), exist_ok=True)
    make_test_image().save(img_path)
    case = [c for c in served["cases"] if c["case"].startswith("画像")][0]
    worst_i = 0.0
    for qid, q in IMAGE_QUESTIONS.items():
        prep = st.prepare({"state": {"task": "Review the attached image."}, "q": q, "images": [img_path]})
        t0 = time.perf_counter()
        p = st.predict(prep)
        ms = (time.perf_counter() - t0) * 1000
        ref = probs_of(case["answers"][qid], prep["names"])
        d = max(abs(a - b) for a, b in zip(p, ref))
        worst_i = max(worst_i, d)
        out["image"].append({"q": qid, "max_abs_diff": d, "tokens": prep["n_tokens"], "ms": ms})
    print(f"画像1枚の3問: 本番との差の最大 {worst_i:.4f}")

    # 学習時の計算と推論時の計算
    rows = [{"state": JA_ITEMS[0][1], "q": JA_ITEMS[0][2]},
            {"state": {"task": "Review the attached image."}, "q": list(IMAGE_QUESTIONS.values())[0], "images": [img_path]}]
    for r in rows:
        prep = st.prepare(r)
        st.model.eval()
        pe = st.predict(prep)
        st.model.train()
        z = st.label_logits(prep)
        pt = mx.softmax(z / prep["T"]).tolist()
        st.model.eval()
        d = max(abs(a - b) for a, b in zip(pe, pt))
        out["train_vs_eval"].append({"image": bool(r.get("images")), "max_abs_diff": d})
    print("学習時と推論時の差:", [round(x["max_abs_diff"], 4) for x in out["train_vs_eval"]])
    out["peak_mlx_gb"] = mx.get_peak_memory() / 1e9
    path = os.path.join(ROOT, "results", "h2o-parity.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("保存:", path)


if __name__ == "__main__":
    main()
