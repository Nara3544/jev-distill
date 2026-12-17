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
import math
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


def validate_response(body, payload, *, expected_returned_model=None):
    """Guard the H2O/Clef benchmark's shared object-keyed response shape.

    This is not verification of the model weights: for example, Clef may echo
    the model field from the request. Repository serve.py has a different API.
    """
    if not isinstance(payload, dict) or "error" in payload:
        raise ValueError("expected a SystemOne response without top-level error")
    model = payload.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("missing response model field")
    if expected_returned_model is not None and model != expected_returned_model:
        raise ValueError("response model field changed or differs from --expect-returned-model")
    questions, answers = body["questions"], payload.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise ValueError("answers must match the SystemOne question keys (not serve.py's list API)")

    def number(x):
        return type(x) is int or type(x) is float and math.isfinite(x)

    def probability(x):
        return number(x) and 0 <= x <= 1

    for key, question in questions.items():
        a = answers[key]
        typ = question["type"]
        if not isinstance(a, dict) or "error" in a or a.get("type") != typ:
            raise ValueError(f"question {key!r}: unexpected answer type or error response")
        if typ == "noul":
            if not probability(a.get("noul")):
                raise ValueError(f"question {key!r}: missing or invalid yes/no probability")
            continue
        criteria = question.get("criteria")
        opts = (set(criteria) if typ == "choice" and isinstance(criteria, dict)
                else {str(i) for i in range(len(criteria))} if typ == "score" and isinstance(criteria, list)
                else None)
        probs = a.get("probabilities")
        if not opts or not isinstance(probs, dict) or set(probs) != opts or not all(map(probability, probs.values())):
            raise ValueError(f"question {key!r}: missing or invalid choice/score probabilities")
        # Clef rounds each answer probability to four decimal places; don't
        # mistake rounding for a wrong contract or infer decisions from ties.
        if not math.isclose(math.fsum(probs.values()), 1.0, rel_tol=0, abs_tol=0.00005 * len(opts) + 1e-8):
            raise ValueError(f"question {key!r}: probabilities do not sum to one")
        if typ == "choice" and (not isinstance(a.get("choice"), str) or a["choice"] not in opts):
            raise ValueError(f"question {key!r}: unexpected selected option")
        if typ == "score" and (not number(a.get("score")) or not 0 <= a["score"] <= len(opts) - 1 + 1e-8):
            raise ValueError(f"question {key!r}: missing or invalid score")
    return model


class ResponseCheck:
    """Keep the returned model field consistent across all cases in one run."""

    def __init__(self, expected_returned_model=None):
        self.model = expected_returned_model

    def check(self, body, payload):
        self.model = validate_response(body, payload, expected_returned_model=self.model)


def timed_case(name, url, body, repeats, warmup, pid, checker=None):
    checker = checker or ResponseCheck()
    for i in range(warmup):
        try:
            checker.check(body, post(url, body))
        except ValueError as e:
            raise ValueError(f"{name}: warmup {i + 1}: {e}") from None
    times, last = [], None
    for i in range(repeats):
        t0 = time.perf_counter()
        last = post(url, body)
        elapsed = (time.perf_counter() - t0) * 1000
        try:
            checker.check(body, last)
        except ValueError as e:
            raise ValueError(f"{name}: trial {i + 1}: {e}") from None
        times.append(elapsed)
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
    ap.add_argument("--expect-returned-model", help="要求に対し返る model 表記（重みの検証ではない）")
    args = ap.parse_args()
    if args.expect_returned_model is not None and not args.expect_returned_model.strip():
        ap.error("--expect-returned-model は空白だけにできません")
    if args.repeats <= 0 or args.warmup < 0:
        ap.error("--repeats は正、--warmup は非負で指定してください")
    extra = json.loads(args.extra)
    if not isinstance(extra, dict) or {"state", "questions", "images"} & extra.keys():
        ap.error("--extra は設定だけを指定するオブジェクトです（state, questions, images は上書き不可）")
    checker = ResponseCheck(args.expect_returned_model)

    def body(d):
        return {"model": "bench", **d, **extra}

    cases = [
        timed_case("文字・短い（約100字、問3つ）", args.url,
                   body({"state": SHORT_STATE, "questions": QUESTIONS}), args.repeats, args.warmup, args.pid, checker),
        timed_case("文字・長い（約3,000字、問3つ）", args.url,
                   body({"state": long_state(), "questions": QUESTIONS}), args.repeats, args.warmup, args.pid, checker),
        timed_case("画像1枚（問3つ）", args.url,
                   body({"state": {"task": "Review the attached image."}, "images": [image_data_url(args.image)],
                         "questions": IMAGE_QUESTIONS}), args.repeats, args.warmup, args.pid, checker),
    ]

    ja, correct, ja_times = [], 0, []
    for label, state, q, gold in JA_ITEMS:
        t0 = time.perf_counter()
        request = body({"state": state, "questions": {"q": q}})
        res = post(args.url, request)
        elapsed = (time.perf_counter() - t0) * 1000
        try:
            checker.check(request, res)
        except ValueError as e:
            raise ValueError(f"日本語 {label}: {e}") from None
        ans = res["answers"]["q"]
        ja_times.append(elapsed)
        ok, got = judge(q, gold, ans)
        correct += ok
        ja.append({"item": label, "gold": gold, "got": got, "ok": ok, "answer": ans})
        print(f"  {'○' if ok else '×'} {label}: 正解 {gold} / 答え {got}")
    print(f"日本語 {correct}/{len(JA_ITEMS)} 問正解、1問の中央値 {statistics.median(ja_times):.0f} ms")

    report = {
        "name": args.name,
        "url": args.url,
        "extra": extra,
        "returned_model_field": checker.model,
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
    try:
        main()
    except ValueError as e:
        raise SystemExit(f"測定中止: {e}") from None
