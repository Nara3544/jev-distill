# jev-distill

Apple Silicon で画像と日本語の指示を読み、選択肢ごとの確率を返すモデルの実験です。現在の生徒モデルは **H2O-Lightning-4B**。言語側の LoRA 蒸留と、画像処理・量子化の軽量化を別々に検証します。Jev と Gemini Decision の出力は教師に使いません。非公式の研究プロジェクトです。

## Mac での利用方針

**使うときに起動し、作業が終わったら終了する**のが基本です。ログイン時の自動起動や常駐は不要です。文章と画像のどちらでも、選択肢ごとの確率を返す使い方を維持します。

[オンデマンド推論 CLI](ONDEMAND.md) ならサーバー不要で、連続利用中も既定で90秒間入力がなければモデルを解放します。単発の処理はコマンドの終了時にモデルを解放します。連続して使う場合は同じプロセスでモデルを再利用し、ローカル API が必要な場合だけ `127.0.0.1` で起動します。サーバーは使い終わったら手動で停止してください。

オンデマンド推論では[画像解像度の自動切り替え](VISION_CASCADE.md)が標準です。操作を示す語を検出した場合は高解像度を使います。全画像で高解像度を使うには `--fixed-resolution` を指定します。

[視覚部分の遅延読み込みと8bit化](VISION_LOADING.md)と[画像LoRAの融合](LORA_FUSION.md) は個別に試せる実験機能です。通常の推論では無効です。

### 現在の推論経路

- 外部の MLX facade は必要時にモデルを読み込み、無操作時に重みを解放します（`FACADE_IDLE_UNLOAD_S` の既定は900秒）。サーバー自体は動き続けます。
- Python から直接使う `H2OStudent` は、選択肢に必要な行だけを読み出し、同じ画像の特徴を再利用できます。モデルの自動解放はありません。

M5 MacBook Air 24 GB で元の H2O 8bit に日本語の開発用282問を直接入力したとき、MLX の再利用キャッシュを 1 GiB に制限すると、読み込み後の中央値は約128 ms、評価中のプロセスのピークは約6.92 GBでした。1 GiB はモデルを含む総メモリの上限ではありません。

### 今後検証する軽量化案（優先順）

- まず一つの推論プロセスで必要時の読み込み、自動解放、キャッシュ上限、画像特徴の再利用を組み合わせる。
- 文章だけのときは画像処理用の重みの読み込みを遅らせる。8bit 版の画像用重みは約 670 MB。実際に減るメモリ量は未測定。
- [専門 LoRA ルーター](EXPERT_ROUTER.md) を使って必要なアダプタだけを読み込み、切り替え時間とメモリを実機で測る。
- 小型モデルで簡単な文章を先に判定する案は後回しにする。両モデルの起動が必要な場合の待ち時間と、小型モデルが自信を持って誤答する頻度を先に確認する。

比較では起動から最初の回答までの時間、連続利用時の応答時間、ピークと待機中のメモリを分けて測ります。正答率と、返した確率が実際の正答率にどれだけ合うかも確認します。

## H2O の実験を再現する

Apple Silicon の Mac 向けの実験です。モデル、教材、学習済みアダプタ、外部コードは同梱していません。利用条件とコードを確認した上で、次の場所に別途用意してください。

環境は PyTorch 用の `.venv` とは別の `.venv-h2o`（Python 3.12）です。動作を確かめた版は `requirements-mac-h2o.lock.txt`（mlx 0.32.5、mlx-vlm 0.7.12、transformers 5.27.1、Pillow 13.0.0 など。mlx-vlm 0.7.12 は PyPI 配布のもので、配布元のリポジトリは Neywa-Labs/mlx-vlm）。入れるかどうかは本人が決めてください（ダウンロードあり）。

```sh
uv venv .venv-h2o --python 3.12
uv pip install --python .venv-h2o/bin/python -r requirements-mac-h2o.lock.txt
HF_HUB_OFFLINE=1 .venv-h2o/bin/python -m unittest discover -s tests   # モデルが無いテストは飛ばす
```

- [MLX 8bit 版](https://huggingface.co/netprojects/H2O-Lightning-4B-MLX-8bit) を `models/h2o-lightning-4b-8bit/` に配置します。公式 shim と tokenizer も必要です。
- [MLX facade](https://github.com/internet-projects/h2o-lightning-mlx/tree/e6c9c12ecd66d5b9705a41da4d410ca423f5447b) を `vendor/h2o-lightning-mlx/` に配置します。画像テストではローカルの Python コードを読み込みます。
- 教材の選別方針は [LICENSES.md](LICENSES.md) を参照してください。出典ごとの利用条件が異なります。

プロジェクト直下で、MLX 用の仮想環境を有効にして実行します。変換には別途約4GBの空き容量が必要です。

```sh
python scripts/h2o_visual_pairs.py models/h2o-lightning-4b-8bit
python scripts/lighten_h2o.py
python scripts/h2o_visual_pairs.py models/h2o-mlp4-experimental
```

[合成画面の測定結果](results/) は蒸留前のものです。左右を入れ替えた12組で、画像を縮小した場合の正答数は8bit版が24/24、言語側の一部を4bit化した試作版が22/24。実際の業務画面やJevと同条件での性能は未検証です。測定はMLX直接実行で、HTTP通信は含みません。

蒸留は [train_h2o_student.py](scripts/train_h2o_student.py)、評価は [eval_h2o_student.py](scripts/eval_h2o_student.py) で開発中です。

## 比較と学習を再開するときの注意

旧データと旧チェックポイントは比較に使いません。教材を用意する際は `prepare_data.py --out data/v2`、画像生成は `make_screen_pairs.py --out data/screens-v3` を使い、学習には新しい実験名を指定します。評価用の日本語問題を開発用の `--dev-ja` に流用しないでください。

- 画像特徴は学習時に最大256件かつ256 MiBのLRUで管理します。`--vision-cache 0` または `--vision-cache-mib 0` で無効になります。参照確率生成時は既定で無効です。`--cache-reference` で有効にできます。これは特徴配列の論理容量で、プロセス全体の使用量とは異なります。キーは元画像の RGB 画素・画素の上下限・processor の設定から作り、ファイル名や更新時刻は使いません（画像を上書きしても古い特徴は使われません）。キャッシュが無効のときはキーも計算しません。
- 評価時は `--repeat-cache-mib` を指定したときだけ同一画像の特徴を再利用します。選択肢の行の再利用はベンチ専用です。画素上限と8bit重みは変更しません。`scripts/bench_h2o_cache.py` で交互計測、`scripts/check_h2o_training_cache.py` で同じ初期値から4ステップの一致を確認できます。いずれもMLX直接実行でHTTPは含みません。
- 評価CLIの `--compare` は新形式の基準結果を使います。結果には行ID・正解・教師分布・予測確率が含まれるため、外部公開前に内容を確認してください。判定（`jevdistill/comparison.py`）は `pass`・`reject`・`incomplete`（比較不成立、採用しない）の3つです。評価セット・設定（画素上限、プロンプト設定、ラベル、版、抽出数と乱数）・行の中身と並び・タグが基準と一致しない、行が飛ばされた、値が NaN や inf、確率が分布でない、結果の集計値が行から計算し直した値と合わない、一度に2つ以上を変えた、のどれかなら `incomplete` です。正誤は「予測の最大が1つだけで正解の位置」とし、予測の同率は誤答に数えます。画像には未見ひな形と書体のほか、`eval_tags` に `small_text`、`digits`、`similar_buttons`、`position_swap`、`anonymous_ui` を該当するものだけ付けます。各区分10行を暫定下限とし、合成画像だけでは実画面の条件を満たしません。実画像は匿名化して手元に保管してください。
- 補助テスト ui32（[Issue #11](https://github.com/Nara3544/jev-distill/issues/11) の追記、評価専用）は、4 業務 × 正解の側（左右）× 緑枠の側（左右）の 16 画面です。各画面に回答文字の対応 2 通り（A=左・B=右と A=右・B=左）があり、計 32 問になります。緑枠は正解と無相関で、文字は同じ業務の画面で同じです。このため緑枠に従う、いつも A、いつも右、文字だけ、のどの近道でも 16/32 にとどまり、左右両方に正解する組は 0/16 です。生成は CPU と Pillow で行い、重みは読みません（macOS のヒラギノを使います）。`data/ui32/` は学習・教材・best 選定から読みません。
  ```sh
  .venv-h2o/bin/python scripts/make_ui32.py            # data/ui32/ に 16 枚と eval.jsonl・manifest.json。中身があれば止まる
  .venv-h2o/bin/python scripts/make_ui32.py --replace  # 作り直す。旧版は data/ui32.old-<時刻> に退避（消さない）
  python scripts/eval_h2o_student.py --name base --sets ja,screens,val,val_kl,jeval,ui32
  python scripts/eval_h2o_student.py --name cand --adapter <LoRA のフォルダ> --sets ja,screens,val,val_kl,jeval,ui32 --compare <基準の結果 JSON>
  ```
  `--sets` に `ui32` を書いたときだけ使います。モデルを読む前に、manifest の行と画像の SHA-256、設計検査、近道の検算を確かめ、合わなければ止めます。基準と候補のどちらか一方だけが ui32 を含む、要求した結果が無い、要求していない結果がある、未知のセット名がある場合は `incomplete` です。ui32 の行は、ID・正解・画面の値・緑枠・対応・選択肢名・ラベル・プロンプトの要約が基準と一致する必要があります。shim が作った選択肢名が対応どおりに逆順でない場合や、同じ組の文字が違う場合も `incomplete` です。未回答は除外せずに誤答として数え、そのうえで `incomplete` にします。`reject` になるのは、新しい誤答、左右両方に正解していた組の退行、新しい順序反転（同じ画面で対応を入れ替えると選ぶ側が変わる）、新しい色反転（緑枠だけを入れ替えると選ぶ側が変わる）のどれかがあるときです。`gate` には本評価と ui32 の両方が入ります。`gate_ui32` は ui32 だけを見たふるいで、pass でも本評価の代わりにはなりません。テストは `python -m unittest tests.test_ui32` です（画像生成のテストは Pillow とヒラギノが無いと飛ばします）。

以下は以前の比較実験の記録です。以下のPyTorch環境はmmBERT用です。

## 過去の実験と比較資料


調べた日: 2026-12-17。数字は各論文・モデルカードの自己申告で、ここでは再現していない。

## 前の案から直したこと
前の案は、公開されている「Jev風」モデル（SII-Decision、Kev、Clef など）と同じく、
**LLM（Qwen）に選択肢1トークンの確率を読ませる方式**を生徒にしていた。
Jev 本体は TypeSafe の説明で「LLMではない」「文章は1語も書かない」モデルで、作りは非公開。
そこで生徒を、文章を生成しない**エンコーダ型**（Laya と同じ作り）に変えた。LLM方式は比較用に残してある。

**Clef-Flash 9B を Mac で試す手順は [CLEF_ON_MAC.md](CLEF_ON_MAC.md)（`scripts/clef_bench.py`）。**

## 2026-12-17 追記：条件を「出力がテキストでなく定型」に直した比較
本人の条件は「元が言語モデルでもよい。出力がテキストでなく定型（確率）で返り、速さが担保されること」。
これで見ると Clef-Flash 9B と LLM＋1回読み出しの4Bも候補に戻る。

| 候補 | M5 24GBでの動作 | 速さ（Mac） | 精度 | ライセンス |
|---|---|---|---|---|
| Clef-Flash 9B（MLX 4bit、同梱の clef_mlx.py か Ollama 0.35.1以上） | 可（DL 6.2GB、ピーク7〜8.6GB） | 1k字句で約0.3秒（M5 Pro/Max の実測、Airは遅め） | Decision Index 41種中約24でJev超え、知識系は負け | Apache-2.0 |
| 4B読み出し（SII-Decision-4B を Clef-Flash などから蒸留） | 可（約2.5〜3GB、推定） | 0.15〜0.3秒（推定） | JEVal 71.9%（蒸留前、Jev 78.4%） | Apache-2.0 |
| mmBERT＋判断ヘッド（下の結論） | 可（約1GB） | 10〜40ms（推定） | 知識系は弱い | MIT |
| Nemotron 3.5 Decision 8B | 難しい（BF16 約17GB、公式は Linux＋NVIDIA GPU のみ、小さい版なし） | Mac の値なし | Decision Index 66（Jev と同点） | OpenMDW 1.1 |

注意: Clef の GGUF（llama.cpp・LM Studio）は判断用のヘッドが入っておらず、確率を出せない。

マルチモーダル: Clef-Flash 9B は画像と動画も入力にとれる（MLX の clef_mlx.py。HTTPサーバー経由は画像のみ）。
画像入力時の速さは未計測。音声を受けられる公開の判断モデルは見当たらない。
小さい画像対応（Valen 0.8〜4B、Intern-Decision、Standard One 3B）は Mac で確率を出す方法が確認できていない。

## 結論（エンコーダ案。上の追記の前に書いたもの）

- **生徒（本命）**: mmBERT-base（約3.1億パラメータ、MIT、8,192トークン、多言語）+ 判断ヘッド。
  軽量版は mmBERT-small（約1.4億）。fp16 で約0.6GB / 約0.3GB。
- **作り**: 問いと選択肢と状況を1本にまとめてエンコーダに通し、各選択肢の前の目印の位置から点数を出して
  選択肢の中で確率にする。全選択肢を1回で同時に採点し、生成はしない（Laya: ModernBERT/mmBERT + 判断ヘッド、
  Apache-2.0、Jev 比で一部の分類タスクで上回り、1問 p50 約33ms と自己申告）。
- **教師**: 当面は SII-Decision の学習データに入っている教師の確率分布 `train_target`（約3.9万問）をそのまま使う。
  この教師は LLM ベースの判断モデル（Qwen3.8-27B）。蒸留で写すのは「確率の出し方」だけで、教師の作りは生徒に移らない。
  Jev 本体を教師にすると同じ種類になるが、有料APIで、出力を学習に使ってよいかは規約で確かめられていない。
- **見込み（推定、根拠は弱い）**: エンコーダは知識をあまり持たないので、知識や推論の問が多い JEVal 全体では
  Jev（78%）にかなり届かない（素の Laya は 26%、学習後の数字は公開されていない）。
  一方、仕分け・振り分け・要否判定のような分類型の問では Jev 並みかそれ以上が狙える。
  速さは 1回 10〜40ms、使用中のメモリ 1GB 前後。**自分の用途の問を足すかどうかで結果が大きく変わる。**

## 候補の比較

| 種類 | モデル | 大きさ | 生成するか | ライセンス | Macで学習 |
|---|---|---|---|---|---|
| 本家 | Jev | 非公開 | しない | 有料API | 不可 |
| **エンコーダ（本命）** | mmBERT-base + 判断ヘッド | 3.1億 | しない | MIT | 数時間 |
| エンコーダ | Laya（多言語版は mmBERT-base） | 3.2億 | しない | Apache-2.0 | 数時間 |
| エンコーダ | mmBERT-small + 判断ヘッド | 1.4億 | しない | MIT | 1〜2時間 |
| LLM由来（双方向） | NVIDIA Nemotron 3.5 Decision 8B | 85億 | しない | OpenMDW 1.1（蒸留可否は未確認） | 難しい（公式は NVIDIA GPU） |
| LLM＋読み出し | Clef-Flash 9B / Clef 27B（Cloudflare） | 90億 / 270億 | 読み出し時はしない | Apache-2.0 | 9B は重い |
| LLM＋読み出し | SII-Decision-27B / 4B | 270億 / 40億 | 読み出し時はしない | Apache-2.0 | 4B は一晩 |

Nemotron 3.5 Decision は Artificial Analysis の Decision Index で 66 と Jev 1.14 と同点（2026-12-16 時点）。
ただし Ministral 3（言語モデル）を元にしており、Mac で動かすには有志の GGUF（約9GB）が要る。

## 手順（Mac で本人が実行する。ここではまだ何も入れていない）

### 0. 準備（2026-12-17 済み：`.venv` に入れた。約0.9GB。H2O の実験は上の `.venv-h2o`）
```bash
cd jev-distill
# 済み: uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements-mac.txt
# 入れた版は requirements-mac.lock.txt（torch 2.15.0 / transformers 5.27.1 / datasets 5.2.0 / numpy 2.5.5）
# 作り直すとき: uv pip install --python .venv/bin/python -r requirements-mac.lock.txt
source .venv/bin/activate
HF_HUB_OFFLINE=1 python -m unittest tests.test_core tests.test_convert tests.test_pipeline   # 教材もモデルも取りに行かない
```
`.venv` には Pillow が無いので、画像を扱うテストを含む全件は `.venv-h2o`（上の H2O の節）で `python -m unittest discover -s tests` として動かします。同じテストは GitHub Actions（`.github/workflows/offline-tests.yml`）でも numpy と Pillow だけで動かします。torch・mlx・モデル・macOS のフォントが要るテストは、無い環境では飛びます。
`tests/test_pipeline.py` は、乱数初期化の小さな ModernBERT と手作りのトークナイザで
`train_encoder.py`（MPS）→ `evaluate.py --fit-temperature` まで通す。`.venv-clef` と `.venv-h2o` は別のまま。

### 1. データ（要了承：ダウンロード 約0.1〜0.5GB）
```bash
python scripts/prepare_data.py --inspect
python scripts/prepare_data.py            # data/train.jsonl, val.jsonl, jeval.jsonl
```

### 2. エンコーダを学習（要了承：ダウンロード 約1.2GB、学習は数時間の見込み）
```bash
python scripts/train_encoder.py --max-steps 20     # 動くか確認
python scripts/train_encoder.py                    # 本番（mmBERT-base、2周）
python scripts/train_encoder.py --backbone jhu-clsp/mmBERT-small --out runs/enc-small
```
メモリが足りなければ config.json の `encoder.max_len` を 1024、`batch_size` を 4 に下げる。

### 3. 評価と温度合わせ
```bash
python scripts/evaluate.py --backend encoder --model runs/enc-base --name enc-base --fit-temperature
```
`results/enc-base.json` に正解率・ECE・Brier・1問あたりの遅延・メモリが出る。
比べる相手: Jev（JEVal 78.4% / ECE 0.053）。

### 4. エンコーダ版のローカル API を必要なときだけ使う（任意）

サーバーを起動し、別のターミナルで curl を実行します。
```bash
python scripts/serve.py --model runs/enc-base      # http://127.0.0.1:8099
curl -s localhost:8099/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "受信メール: 明日10時の打ち合わせを30分後ろにずらせますか？",
  "questions": [
    {"id":"reply","type":"noul","question":"返信が必要か"},
    {"id":"kind","type":"choice","question":"種類","options":["予定調整","請求","雑談"]},
    {"id":"urgency","type":"score","question":"急ぎ度","min":0,"max":5}]}'
```
使い終わったら起動したターミナルで Ctrl+C を押します。通常の利用では LaunchAgents の設定は不要です。

## 自分の用途で精度を上げる（任意、効果が一番大きい）
1. 実際に判断させたい場面の問を 300〜2,000 問、共通形式の JSONL で作る。
2. 教師で確率を付ける（`scripts/teacher_label.py`、MLX で LLM 方式の教師を動かす）。
3. `data/train.jsonl` に混ぜて学習し直す。日本語の判断はここで足す（JEVal は英語と中国語のみ）。

## 比較用（LLM方式）
`scripts/train_student.py`（MLX、LoRA）と `scripts/export_student.sh` は、LLM に1トークンの確率を読ませる方式。
SII-Decision-4B から学習して同じ JEVal で並べれば、エンコーダ型との差が測れる（約9GB、一晩）。

## ファイル
- `jevdistill/encoder_inputs.py` エンコーダ型の入力（目印つき、torch 不要）
- `jevdistill/encoder_model.py` エンコーダ＋判断ヘッド、学習・推論の部品
- `jevdistill/schema.py` 共通形式と変換、評価データとの重複チェック
- `jevdistill/metrics.py` 正解率・ECE・Brier・温度合わせ
- `jevdistill/api.py` Jev 風 API の入出力（Jev 本家の項目名と完全一致かは未確認）
- `jevdistill/prompt.py`, `jevdistill/readout.py` LLM方式（比較用）
- `scripts/` 各手順、`tests/test_core.py` テスト

## まだ確かめていないこと
- PyTorch の部分は小さな乱数モデルで MPS 上の学習・評価まで確かめた（2026-12-17）。mmBERT 本体ではまだ。最初に `--max-steps 20` で試すこと。
- MLX の部分（LLM方式）はこの `.venv` に入れていない。
- mmBERT が日本語をどれくらい扱えるか（1,800言語超と書かれているが日本語の数字は見ていない）。
  日本語が弱ければ日本語専用のエンコーダ（ModernBERT-ja など）に替える。
- 精度・速さ・学習時間はすべて推定。

## ライセンス
mmBERT は MIT、Laya は Apache-2.0。SII の学習データと JEVal は元データごとのライセンスが混在している。
元データごとに調べた結果は [LICENSES.md](LICENSES.md) と `licenses.json`。
`prepare_data.py` は既定で Apache-2.0 で配れる見込みの元データだけを使う（原典未確認の hold 10種を除いたので、約2.6万問より減る。実数は `data/train_sources.json`）。JEVal は評価専用。
