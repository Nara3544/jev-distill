#!/usr/bin/env python3
"""蒸留した生徒モデルを常駐させる小さなサーバー（Mac 内だけで待ち受け）。

  python scripts/serve.py --model runs/enc-base                      # 本命（エンコーダ型）
  python scripts/serve.py --backend llm --model runs/student-4b-q4  # 比較用（LLM方式）
  curl -s localhost:8099/v1/systemone -d '{"state":"...","questions":[{"type":"noul","question":"..."}]}'

- 127.0.0.1 のみで待ち受ける（外から届かない）
- モデルは1つだけ読み込み、リクエストは順番に処理する
- calibration.json があれば温度をかける
- 依存は PyTorch+transformers（エンコーダ）または MLX（LLM方式）と標準ライブラリ
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jevdistill.api import BadRequest, to_answer, to_records  # noqa: E402
from jevdistill.metrics import apply_temperature  # noqa: E402

LOCK = threading.Lock()
STATE = {}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *a):  # 標準出力を静かにする
        pass

    def do_GET(self):
        if self.path in ("/health", "/v1/models"):
            return self._send(200, {"ok": True, "model": STATE["name"]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/v1/systemone", "/v1/decide"):
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 2_000_000:
                return self._send(413, {"error": "body too large"})
            body = json.loads(self.rfile.read(n) or b"{}")
            recs = to_records(body)
        except (BadRequest, json.JSONDecodeError) as e:
            return self._send(400, {"error": str(e)})
        t = time.perf_counter()
        with LOCK:
            preds = STATE["reader"].predict(recs)
        T = STATE["T"]
        answers = [to_answer(r, apply_temperature(p["logprobs"], T) if p else None)
                   for r, p in zip(recs, preds)]
        n_in = len(STATE["reader"].tok.encode(recs[0]["state"], add_special_tokens=False))
        self._send(200, {"model": STATE["name"], "answers": answers,
                         "usage": {"input_tokens": n_in, "output_tokens": 0},
                         "latency_ms": round(1000 * (time.perf_counter() - t), 1)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["encoder", "llm"], default="encoder")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    args = ap.parse_args()
    cfg = json.load(open(args.config))["serve"]
    if args.backend == "encoder":
        from jevdistill.encoder_model import EncoderPredictor
        STATE["reader"] = EncoderPredictor(args.model)
    else:
        from jevdistill.readout import load_reader
        STATE["reader"] = load_reader(args.model, args.adapter)
    STATE["name"] = os.path.basename(os.path.normpath(args.model))
    cal = os.path.join(args.adapter or args.model, "calibration.json")
    STATE["T"] = json.load(open(cal))["temperature"] if os.path.exists(cal) else 1.0
    # 最初の1回は遅いので温めておく
    STATE["reader"].predict([{"id": "w", "type": "noul", "state": "warmup", "question": "ok?",
                              "options": ["false", "true"]}])
    srv = ThreadingHTTPServer((cfg["host"], cfg["port"]), Handler)
    print(f"listening on http://{cfg['host']}:{cfg['port']}  (T={STATE['T']})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
