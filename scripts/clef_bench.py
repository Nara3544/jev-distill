"""Clef-Flash 9B（MLX 4bit）を Mac でそのまま動かし、文字と画像での判断の速さとメモリを測る。

使い方（jev-distill フォルダで、.venv-clef を有効にしてから）:
    python scripts/clef_bench.py --model models/clef-flash-4bit
    python scripts/clef_bench.py --model models/clef-flash-4bit --image ~/Desktop/receipt.jpg

結果は results/clef-bench.json に保存し、要約を画面に出す。
モデルの読み込みには、モデルと一緒に配られている clef_mlx.py を使う（GGUF は確率を出せないので使わない）。
"""
import argparse
import json
import os
import platform
import resource
import statistics
import sys
import time

# ---- 測る問（Jev と同じ形の定型の問だけ。答えは確率で返る） ----
QUESTIONS = {
    "reply_needed": {"type": "noul", "instructions": "Does this message need a reply from me?"},
    "kind": {
        "type": "choice",
        "instructions": "What kind of message is this?",
        "criteria": {
            "schedule": "Scheduling or rescheduling a meeting",
            "billing": "Invoices, payments or money",
            "incident": "Something is broken or failing",
            "chat": "Casual talk, nothing to do",
        },
    },
    "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today", "Right now"]},
}

SHORT_STATE = (
    "受信メール（田中さんより）: 明日10時の打ち合わせ、30分後ろにずらせますか？"
    "会議室は同じで大丈夫です。難しければ別の日でも構いません。"
)

IMAGE_QUESTIONS = {
    "is_receipt": {"type": "noul", "instructions": "Is this image a receipt?"},
    "total_legible": {"type": "noul", "instructions": "Is the total amount clearly readable?"},
    "category": {
        "type": "choice",
        "instructions": "What is this expense for?",
        "criteria": {"food": "Food or drinks", "travel": "Transport or travel", "other": "Anything else"},
    },
}


def long_state(target_chars=3000):
    """約1,000トークン前後の状態（長めのメールの束）を作る。"""
    base = (
        "From: support@example.com\nSubject: 決済エラーについて\n"
        "本日9時ごろから、一部のお客さまで決済が失敗する事象が発生しています。"
        "現在原因を調査中で、復旧の見込みは未定です。影響範囲はクレジットカード決済のみで、"
        "コンビニ払いは正常に動いています。続報は1時間ごとにお送りします。\n\n"
    )
    out = ""
    while len(out) < target_chars:
        out += base
    return out


def make_test_image():
    """画像を渡されなかったとき用に、レシート風の画像をその場で作る（ダウンロード不要）。"""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (600, 800), "white")
    d = ImageDraw.Draw(img)
    lines = [
        "CAFE SAMPLE",
        "2026-12-17 12:34",
        "",
        "Coffee          480",
        "Sandwich        650",
        "Cookie          220",
        "",
        "TOTAL         1,350",
        "",
        "Thank you!",
    ]
    y = 60
    for line in lines:
        d.text((60, y), line, fill="black")
        y += 50
    return img


def peak_memory_gb():
    """MLX が使ったメモリの最大値（GB）。版によって関数の場所が違うので両方試す。"""
    try:
        import mlx.core as mx

        for fn in ("get_peak_memory",):
            if hasattr(mx, fn):
                return getattr(mx, fn)() / 1e9
        if hasattr(mx, "metal") and hasattr(mx.metal, "get_peak_memory"):
            return mx.metal.get_peak_memory() / 1e9
    except Exception:
        pass
    return None


def reset_peak_memory():
    try:
        import mlx.core as mx

        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
            mx.metal.reset_peak_memory()
    except Exception:
        pass


def rss_gb():
    """プロセス全体の最大常駐メモリ（GB）。macOS はバイト単位。"""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = min(len(xs) - 1, max(0, int(round(p / 100 * (len(xs) - 1)))))
    return xs[k]


def run_case(name, fn, repeats, warmup):
    for _ in range(warmup):
        fn()
    reset_peak_memory()
    times, last = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        times.append((time.perf_counter() - t0) * 1000)
    res = {
        "case": name,
        "repeats": repeats,
        "p50_ms": round(statistics.median(times), 1),
        "p95_ms": round(pct(times, 95), 1),
        "min_ms": round(min(times), 1),
        "mlx_peak_gb": None if peak_memory_gb() is None else round(peak_memory_gb(), 2),
        "answers": (last or {}).get("answers") if isinstance(last, dict) else None,
        "usage": (last or {}).get("usage") if isinstance(last, dict) else None,
    }
    print(f"[{name}] 中央値 {res['p50_ms']} ms / 95% {res['p95_ms']} ms / MLXピーク {res['mlx_peak_gb']} GB")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/clef-flash-4bit", help="hf download で落としたフォルダ")
    ap.add_argument("--image", default=None, help="試したい画像（省略時はレシート風の画像を作る）")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="results/clef-bench.json")
    args = ap.parse_args()

    model_dir = os.path.abspath(os.path.expanduser(args.model))
    if not os.path.exists(os.path.join(model_dir, "clef_mlx.py")):
        sys.exit(f"{model_dir} に clef_mlx.py がありません。手順の「2. ダウンロード」を先にしてください。")
    sys.path.insert(0, model_dir)
    import clef_mlx  # noqa: E402  モデルと一緒に配られている読み込み用プログラム

    t0 = time.perf_counter()
    model = clef_mlx.load(model_dir)
    load_s = time.perf_counter() - t0
    print(f"読み込み {load_s:.1f} 秒、常駐メモリ {rss_gb():.2f} GB")

    def text_req(state):
        return lambda: model.systemone({"model": "clef-flash", "state": state, "questions": QUESTIONS})

    from PIL import Image

    img = Image.open(os.path.expanduser(args.image)).convert("RGB") if args.image else make_test_image()

    import mlx.core as mx

    def image_req():
        # predict() は確率の辞書だけを返すので、logits() から文字のときと同じ形（answers・usage）に組み直す
        enc, logits = model.logits(
            {"state": {"task": "Review the attached image."}, "images": [img], "questions": IMAGE_QUESTIONS}
        )
        answers = {
            q.question_id: clef_mlx.systemone_answer(
                IMAGE_QUESTIONS[q.question_id],
                dict(zip(q.option_ids, mx.softmax(lg.astype(mx.float32)).tolist())),
            )
            for q, lg in zip(enc.questions, logits)
        }
        return {"answers": answers, "usage": {"input_tokens": len(enc.input_ids), "output_tokens": 0}}

    results = [
        run_case("文字・短い（約100字、問3つ）", text_req(SHORT_STATE), args.repeats, args.warmup),
        run_case("文字・長い（約3,000字、問3つ）", text_req(long_state()), args.repeats, args.warmup),
        run_case("画像1枚（問3つ）", image_req, args.repeats, args.warmup),
    ]

    report = {
        "model": model_dir,
        "machine": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "load_seconds": round(load_s, 1),
        "max_rss_gb": round(rss_gb(), 2),
        "cases": results,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n最大常駐メモリ {report['max_rss_gb']} GB。結果は {args.out} に保存しました。")
    print("答えの例（短い文字）:", json.dumps(results[0]["answers"], ensure_ascii=False, default=str)[:600])


if __name__ == "__main__":
    main()
