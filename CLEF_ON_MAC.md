# Clef-Flash 9B を Mac（M5 Air 24GB）で動かして速さを測る

Clef-Flash 9B は Cloudflare の判断モデル（Apache-2.0）。文章は書かず、問ごとに確率を定型で返す。
文字・画像・動画を入力にとれる。ここでは文字（短い・長い）と画像1枚で、1回の判断にかかる時間とメモリを測る。

必要なもの: macOS 15 以上、Python 3.10 以上、空き容量 約8GB。
使うもの: MLX（Apple 製）、mlx-vlm、モデル本体（mlx-community/clef-flash-4bit、約6.2GB）。
モデルと一緒に配られている読み込み用プログラム clef_mlx.py を動かす。GGUF 版（llama.cpp・LM Studio）は確率を出せないので使わない。

## 1. 入れる（インストール 約0.5GB）
ターミナルで jev-distill フォルダに移ってから、そのまま貼り付ける。
```bash
python3 -m venv .venv-clef
source .venv-clef/bin/activate
pip install --upgrade pip
pip install "mlx-vlm>=0.7.4,<0.8" "huggingface_hub[hf_xet]" pillow
```
本体と別の箱（.venv-clef）に入れるので、要らなくなったら `rm -rf .venv-clef` で消せる。

## 2. ダウンロード（約6.2GB）
```bash
hf download mlx-community/clef-flash-4bit --local-dir models/clef-flash-4bit
```

## 3. 速さとメモリを測る（数分）
```bash
python scripts/clef_bench.py --model models/clef-flash-4bit
```
自分の画像で試すときは `--image ~/Desktop/写真.jpg` を足す（省略するとレシート風の画像をその場で作る）。
3通り（文字・短い、文字・長い、画像1枚）を各20回測り、中央値・95%値・メモリを表示して
`results/clef-bench.json` に保存する。終わったらこのファイルの中身を送ってくれれば、比較表に入れる。

目安（他の Mac の実測）: M5 Pro・M5 Max で文字1,000字句ほど約0.3秒、ピーク 7〜8.6GB。Air はこれより遅い見込み。画像は未計測。

## 4. 必要なときだけ他のアプリから呼ぶ（任意）

使い終わったらサーバーを起動したターミナルで Ctrl+C を押してください。
```bash
cd models/clef-flash-4bit
python clef_mlx.py serve --host 127.0.0.1 --port 8000
```
別のターミナルから:
```bash
curl -s http://127.0.0.1:8000/v1/systemone -H "Content-Type: application/json" -d '{
  "model": "clef-flash",
  "state": "受信メール: 明日10時の打ち合わせを30分後ろにずらせますか？",
  "questions": {
    "reply_needed": {"type": "noul", "instructions": "Does this need a reply?"},
    "kind": {"type": "choice", "criteria": {"schedule": "Scheduling", "billing": "Money", "chat": "Casual"}},
    "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today"]}
  }
}'
```
画像は `"images": ["data:image/jpeg;base64,..."]` のように渡す（サーバー経由は画像のみで、動画は不可）。
サーバーには認証がないので、`127.0.0.1`（この Mac の中だけ）のまま使う。

## 片付け
```bash
deactivate
rm -rf .venv-clef models/clef-flash-4bit
```

## うまくいかないとき
- `mlx-vlm` の版が違うと警告が出る。動作確認されているのは mlx 0.32.3、mlx-lm 0.32.0、mlx-vlm 0.7.4。
  警告で止まるなら `pip install "mlx-vlm==0.7.4"`。
- メモリが足りないときは他のアプリを閉じる。`--repeats 5` で回数を減らしてもよい。
- `clef_mlx.py がありません` と出たら、2. のダウンロードが終わっているか確かめる。

出典: https://huggingface.co/mlx-community/clef-flash-4bit 、https://huggingface.co/Cloudflare/clef-flash
（スクリプトはこの作業環境に MLX を入れられないため、構文の確認だけ。最初の実行で何か出たら、そのまま送ってほしい。）
