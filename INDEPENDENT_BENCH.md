# 独立最終評価ベンチ（ib-v1）

日本語の判断と画面の読み取りの難問 1000 問（500 組）。**最終評価だけ**に使う。学習、dev、best 選び、候補の選抜、類題づくりには使わない。

- 置き場所: `data/independent-bench/v1`（`eval.jsonl`、`img/` 520 枚、`manifest.json`。ファイルは読み取り専用）
- 固定 digest: `4b9ceb918e679b2d5476022c343592fd7463ef070fc6ad9f480b70d4eabfbe2e`
- 検査結果: `results/independent-bench/check.json`（2026-12-18、誤り 0・警告 0）

## 中身

| 分野 | 問 | 例 |
|---|---:|---|
| business 業務判断 | 200 | 口語の返事、規程の例外、あいまいな宛先、指示の変更 |
| numeric 数値 | 160 | 税と送料、営業日、割合、単位、時差、請求書の画像 |
| safety 安全 | 160 | 振込先の変更、承認通知、共有の範囲、偽のサインイン画面 |
| screen 画面認識 | 180 | 入力エラー、予定表、未読、グラフ、件数バッジ |
| action 操作 | 160 | 押すボタン、対象の行、次の操作、エラーへの対応 |
| state 状態変化 | 140 | 在庫の記録、注文の状態、操作前後の 2 枚比較 |

文字 544 問、画像 456 問。はい・いいえ 440 問、選択 560 問。

- 2 問で 1 組。判定に効く 1 か所だけが違い、正解が変わる。画像の組は文章が同じで画像だけが違う。
- 正解は規則から計算する。教師モデルの出力は使わず、`target` は常に null。外部の教材も使っていない。
- 主な指標は**両問正解率**（組の 2 問とも正解）。片方に決め打ちする解き方は 0 になる。

## 使い方

`.venv-h2o` で動かす。`generate`・`check`・`score`・`compare` は CPU だけ。

```sh
# 固定版の確認（作り直しと描き直しの一致も見る）
.venv-h2o/bin/python scripts/make_independent_bench.py check --regen --rerender \
  --expect-digest 4b9ceb918e679b2d5476022c343592fd7463ef070fc6ad9f480b70d4eabfbe2e
# 予測（GPU を使う。学習中は動かさない）
.venv-h2o/bin/python scripts/predict_independent_bench.py --out results/independent-bench/pred-base.jsonl
.venv-h2o/bin/python scripts/predict_independent_bench.py --adapter runs/h2o-student/<name>/best \
  --out results/independent-bench/pred-final.jsonl
# 基準と最終候補の比較（pass=0 / reject=1 / incomplete=2）
.venv-h2o/bin/python scripts/make_independent_bench.py compare --base results/independent-bench/pred-base.jsonl \
  --cand results/independent-bench/pred-final.jsonl --label final --out results/independent-bench/compare-final.json
# テスト
.venv-h2o/bin/python -m unittest tests.test_independent_bench
```

採点のたびに `results/independent-bench/ledger.jsonl` へ記録する。同じ版で採点した候補が 3 種類を超えると止まる。

## 検査していること

- 正解の再計算と、問題文の作り直しの一致。文字のひな形 19 種のうち 14 種は、問題文だけを読む別実装でも解き、全問一致した（テスト）。
- 重複: ベンチ内の本文（問いの向きだけ違うものも含む）と画像。既存データ（jsonl 26 本 94,572 行、画像 3,443 枚）との本文・画像・id の一致は 0。16 文字の断片の共有も 0。見た目が最も近い既存画像でも差分ハッシュは 256 ビット中 16 ビット違い、基準の 12 以下は 0 枚。
- 近道: 正解の位置、決め打ち、選択肢の長さ、決まった語、語の統計、組の片側だけに出る語、画面上の位置、強調色。
- 改変: 行、画像、画像のパス、余分な画像。学習・評価側のコードと `runs/` の設定からの参照。

## 限界

- **モデルではまだ解かせていない。** 実際の難しさ、正答率、予測スクリプトの実モデルでの動作は未確認。
- 口語・言い回し・あいまいさ・引き継ぎの 5 ひな形と画像の正解は、規則と抜き取りの目視だけで確かめた。人による全問の確認はしていない。
- ひな形は 32 種。1000 問は互いに独立ではないので、ひな形別・分野別の値も見る。
- 一度も正解にならない引っかけの選択肢がある。消去できると偶然の正答率は最大 0.5 になる（`check.json` の `never_correct_options`）。
- 既存データとの重なりは検査した時点のもの。保留中の `data/incoming` は調べていない。**学習データを足したら `check` をやり直す。**
- 描き直しの一致は macOS 同梱のヒラギノと Pillow の版に依存する（`manifest.json` に記録）。採点には保存済みの画像を使うので影響しない。

## 変更するとき

v1 は作り直さない。誤りを直す場合は版と置き場所を変え、古い版の点数とは比べない。
