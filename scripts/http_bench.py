"""Jev 形式の HTTP サーバー（/v1/systemone）を、clef_bench.py と同じ入力で測る。モデルをまたいで同じ条件で比べる用。

使い方:
    python scripts/http_bench.py --url http://127.0.0.1:8741/v1/systemone --name h2o-8bit --pid <サーバーのPID>
    python scripts/http_bench.py --url http://127.0.0.1:8000/v1/systemone --name clef-4bit --pid <PID>

測るもの: 文字・短い / 文字・長い / 画像1枚 の速さ（各 --repeats 回、HTTP の往復を含む）と、日本語の判断15問の正解数。
メモリは --pid のプロセスの phys_footprint_peak（macOS の footprint。GPU 側の MLX の確保も含む）。
結果は results/http-bench-<name>.json に保存する。
"""
import argparse
import base64
import io
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clef_bench import IMAGE_QUESTIONS, QUESTIONS, SHORT_STATE, long_state, make_test_image, pct  # noqa: E402

# ---- 日本語の判断（正解つき）。仕分け・要否・急ぎ・知識・読解を混ぜる ----
JA_ITEMS = [
    ("返信要否・依頼", "受信メール（佐藤さん）: 見積書の金額を確認して、今日中にOKかどうか返事をください。",
     {"type": "noul", "instructions": "このメールに返信が必要か"}, True),
    ("返信要否・通知", "受信メール: 【自動送信】ご注文の商品を発送しました。お問い合わせ番号は 1234-5678 です。このメールへの返信は不要です。",
     {"type": "noul", "instructions": "このメールに返信が必要か"}, False),
    ("迷惑メール", "件名: 【緊急】あなたのアカウントが停止されました。24時間以内に下のリンクからカード番号を入力してください。",
     {"type": "noul", "instructions": "これは詐欺・フィッシングのメールか"}, True),
    ("迷惑メール・正常", "件名: 来週の定例会議の資料です。山田さん、添付のスライドを事前に見ておいてください。",
     {"type": "noul", "instructions": "これは詐欺・フィッシングのメールか"}, False),
    ("種類・請求", "受信メール: 11月分のご利用料金 3,300円 の請求書を添付します。お支払い期限は12月25日です。",
     {"type": "choice", "instructions": "このメールの種類は",
      "criteria": {"schedule": "予定の調整", "billing": "請求・支払い", "incident": "障害・トラブル", "chat": "雑談"}}, "billing"),
    ("種類・障害", "Slack: 本番のログイン画面が真っ白になっていて、お客さんが誰も入れません！",
     {"type": "choice", "instructions": "このメッセージの種類は",
      "criteria": {"schedule": "予定の調整", "billing": "請求・支払い", "incident": "障害・トラブル", "chat": "雑談"}}, "incident"),
    ("種類・雑談", "LINE: 昨日のラーメン屋めっちゃ美味しかったね〜また行こう！",
     {"type": "choice", "instructions": "このメッセージの種類は",
      "criteria": {"schedule": "予定の調整", "billing": "請求・支払い", "incident": "障害・トラブル", "chat": "雑談"}}, "chat"),
    ("急ぎ度・高", "Slack: 決済が全部失敗しています。今この瞬間も売上が止まっています。",
     {"type": "score", "instructions": "どのくらい急ぐか", "criteria": ["急がない", "今週中", "今日中", "今すぐ"]}, 3),
    ("急ぎ度・低", "メール: 来年の社員旅行の行き先アンケートです。気が向いたら答えてください。締め切りは特にありません。",
     {"type": "score", "instructions": "どのくらい急ぐか", "criteria": ["急がない", "今週中", "今日中", "今すぐ"]}, 0),
    ("感情", "レビュー: 届いた商品が壊れていて、問い合わせても3日返事がありません。二度と買いません。",
     {"type": "choice", "instructions": "このレビューの気持ちは",
      "criteria": {"pos": "満足している", "neu": "どちらでもない", "neg": "不満・怒っている"}}, "neg"),
    ("知識・地理", "質問に答える。",
     {"type": "choice", "instructions": "日本で一番高い山は",
      "criteria": {"a": "北岳", "b": "富士山", "c": "奥穂高岳", "d": "槍ヶ岳"}}, "b"),
    ("知識・歴史", "質問に答える。",
     {"type": "choice", "instructions": "江戸幕府を開いたのは誰か",
      "criteria": {"a": "織田信長", "b": "豊臣秀吉", "c": "徳川家康", "d": "足利尊氏"}}, "c"),
    ("読解・日付", "メモ: 打ち合わせは当初12月20日（金）の予定だったが、先方の都合で1日前倒しになった。",
     {"type": "choice", "instructions": "打ち合わせは何日になったか",
      "criteria": {"a": "12月19日", "b": "12月20日", "c": "12月21日"}}, "a"),
    ("読解・計算", "レシート: コーヒー 480円、サンドイッチ 650円、クッキー 220円。",
     {"type": "noul", "instructions": "合計は1,500円を超えるか"}, False),
    ("敬語の要否", "これから送る相手: 取引先の部長。内容: 納期が1週間遅れることのお詫び。",
     {"type": "noul", "instructions": "このメッセージは敬語で書くべきか"}, True),
]


def post(url, body, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def peak_footprint_mb(pid):
    if not pid:
        return None
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"phys_footprint_peak:\s*([\d.]+)\s*(KB|MB|GB)", out)
    if not m:
        return None
    v, unit = float(m.group(1)), m.group(2)
    return round(v / 1024 if unit == "KB" else v * 1024 if unit == "GB" else v, 0)


def image_data_url(path):
    from PIL import Image

    img = Image.open(os.path.expanduser(path)).convert("RGB") if path else make_test_image()
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def timed_case(name, url, body, repeats, warmup, pid):
    for _ in range(warmup):
        post(url, body)
    times, last = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = post(url, body)
        times.append((time.perf_counter() - t0) * 1000)
    res = {
        "case": name,
        "repeats": repeats,
        "p50_ms": round(statistics.median(times), 1),
        "p95_ms": round(pct(times, 95), 1),
        "min_ms": round(min(times), 1),
        "footprint_peak_mb_so_far": peak_footprint_mb(pid),
        "answers": last.get("answers"),
        "usage": last.get("usage"),
    }
    print(f"[{name}] 中央値 {res['p50_ms']} ms / 95% {res['p95_ms']} ms / ピーク {res['footprint_peak_mb_so_far']} MB")
    return res


def judge(q, gold, ans):
    if q["type"] == "noul":
        return (ans["noul"] >= 0.5) == gold, round(ans["noul"], 3)
    if q["type"] == "choice":
        return ans["choice"] == gold, ans["choice"]
    probs = ans["probabilities"]
    top = max(probs, key=probs.get)
    return int(top) == gold, int(top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pid", type=int, default=None, help="メモリを測るサーバーのプロセス（MLX を動かしている側）")
    ap.add_argument("--image", default=None)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--extra", default="{}", help='全リクエストに足す項目（例: {"attention_mode": "one-way"}）')
    args = ap.parse_args()
    extra = json.loads(args.extra)

    def body(d):
        return {"model": "bench", **d, **extra}

    cases = [
        timed_case("文字・短い（約100字、問3つ）", args.url,
                   body({"state": SHORT_STATE, "questions": QUESTIONS}), args.repeats, args.warmup, args.pid),
        timed_case("文字・長い（約3,000字、問3つ）", args.url,
                   body({"state": long_state(), "questions": QUESTIONS}), args.repeats, args.warmup, args.pid),
        timed_case("画像1枚（問3つ）", args.url,
                   body({"state": {"task": "Review the attached image."}, "images": [image_data_url(args.image)],
                         "questions": IMAGE_QUESTIONS}), args.repeats, args.warmup, args.pid),
    ]

    ja, correct, ja_times = [], 0, []
    for label, state, q, gold in JA_ITEMS:
        t0 = time.perf_counter()
        ans = post(args.url, body({"state": state, "questions": {"q": q}}))["answers"]["q"]
        ja_times.append((time.perf_counter() - t0) * 1000)
        ok, got = judge(q, gold, ans)
        correct += ok
        ja.append({"item": label, "gold": gold, "got": got, "ok": ok, "answer": ans})
        print(f"  {'○' if ok else '×'} {label}: 正解 {gold} / 答え {got}")
    print(f"日本語 {correct}/{len(JA_ITEMS)} 問正解、1問の中央値 {statistics.median(ja_times):.0f} ms")

    report = {
        "name": args.name,
        "url": args.url,
        "extra": extra,
        "footprint_peak_mb": peak_footprint_mb(args.pid),
        "cases": cases,
        "japanese": {"correct": correct, "total": len(JA_ITEMS),
                     "p50_ms": round(statistics.median(ja_times), 1), "items": ja},
    }
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", f"http-bench-{args.name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"プロセスのピーク {report['footprint_peak_mb']} MB。結果は {out}")


if __name__ == "__main__":
    main()
