# 2 段階解像度カスケード（vision_cascade / 施策 4）

単一 `H2OStudent`（または `ImageRoute` ラッパ）上で、画像入力を低解像度（既定 `max_pixels = 393,216`）で先読みし、低確信・接戦・細字数値・進捗・Box 座標などだけを高解像度（`1,638,400` または `student.max_pixels`）へ回します。

オンデマンド推論では操作語を含む画像判断を高解像度に固定した自動調整が標準です。単独の VisionCascade は従来どおり明示的に有効化します。

M5 Air で200ステップ版の画像LoRAを使い、画像キャッシュを無効にして高解像度固定と新設定を順に測定しました。画像178/180、ペア88/90、業務画面32/32で全回答が一致しました。画像180問の中央値は1726msから1513ms、全212問の合計は362秒から327秒になりました。画像NLLは0.06985から0.07048へ微増しました。既知の誤答を基に調整した評価セットでの結果で、未知の画面での精度は未確認です。

---

## 既定とファイル構成

- **既定は高解像度維持**: `CascadeConfig.enabled = False`、`VisionCascade(student)` は既定オフ、`predict_with_cascade(student, row)` は `enabled=False` が既定です。明示オプトインした場合のみ低解像度先読みが有効になります。
- **既存ファイル無変更**: 既存の `jevdistill/h2o_student.py`・`image_route.py`・`.gitignore` などは変更していません。`.gitignore` が許可リスト方式のため、`VISION_CASCADE.md` を git 管理に含めるかどうかは持ち主が `.gitignore` で判断してください。

| ファイル | 役割 |
|---|---|
| [jevdistill/vision_cascade.py](jevdistill/vision_cascade.py) | `CascadeConfig`, `CascadeDecision`, `VisionCascade`, `predict_with_cascade`, `resolution_context`, 入力判定, 比較集計 `compare_cascade_runs` |
| [scripts/check_vision_cascade.py](scripts/check_vision_cascade.py) | CPU 模擬検証（`--mode cpu`）・後日用の実機 GPU A/B 比較（`--mode gpu`）・JSONL 比較（`--mode compare-jsonl`）CLI |
| [tests/test_vision_cascade.py](tests/test_vision_cascade.py) | 単体テスト（既定高解像度、リーク禁止、キャッシュ混同防止、例外復元、比較指標、CLI ガード） |
| [VISION_CASCADE.md](VISION_CASCADE.md) | 仕様・使い方・CPU 検証記録 |

---

## 判定規則（入力のみ・リーク禁止）

1. **許容入力欄の分離（`sanitized_input_row` / `input_view`）**
   - 判定および Stage 2 再前処理に使うのは `INPUT_FIELDS`（`images`, `state`, `type`, `question`, `options`, `option_texts`, `option_keys`, `q` の入力用キーのみ）だけです。
   - `gold`, `target`, `ref`, `eval_tags`, `tags`, `template`, `family`, `ui32`, `layout`, `font`, `heldout_template`, `id`, `pair_id`, `split`, `source` などは一切参照せず、Stage 2 の `student.prepare()` にも渡しません。
2. **Stage 1 前の直行判定（`_plan_input`）**
   - `enabled=False` → `disabled_high`（高解像度 1 回）
   - 画像なし → `text_only`（1 回）
   - `pre_escalate_fine_text=True` かつ以下の入力手掛かりあり → `high_direct`（低解像度を飛ばして高解像度直行）:
     - `box_or_coords`: `response_format` / `box` 指定、または `bbox_2d`・`座標` 等の指定
     - `progress_or_gauge`: 問い（`ask`）に `進捗`・`進み具合`・`バーの長さ`・`割合`・`ゲージ`・`グラフ`・`progress` 等を含む
     - `fine_text_or_numbers`: 問い（`ask`）に `細字`・`小さい文字`・`金額`・`請求額`・`入金額`・`予算`・`締切`・`時刻`・`最終更新`・`更新され`・`在庫数`・`注文数`・金額リテラル等を含む
   - 元画像が 32 px 境界切り上げ後でも `low_max_pixels` 以下（`image_fits_low_res`）→ `native_small_image`（縮小されないため 1 回）
   - それ以外 → `low_first`（`low_max_pixels` で Stage 1 実行）
3. **Stage 1 → Stage 2 エスカレーション判定（`should_escalate_probs`）**
   - 次のいずれかに当たれば Stage 2（高解像度）で再前処理・再推論し、`escalated_high` として高解像度側の確率を返します:
     - 最大確率の同率タイ（`tie_top_prob`）
     - `max(p_low) < min_confidence`（既定 `0.88`、`low_confidence`）
     - `min_margin > 0` かつ `p_top1 - p_top2 < min_margin`（既定 `0.20`、`low_margin`）
     - `max_entropy` 設定時に `entropy(p_low) > max_entropy`（`high_entropy`）

---

## キャッシュ混同防止と例外時の設定復元

- **キャッシュ混同防止**: `H2OStudent._image_features()` は呼び出し時点の `(self.min_pixels, self.max_pixels)` をメモリキャッシュ（`FeatureCache`）とディスクキャッシュ（`DiskFeatureCache`）のキーに含めます。`VisionCascade` は `prepare()` と `predict()` の**両方**を解像度ごとの `resolution_context(...)` 内で実行するため、低解像度特徴が高解像度キーに混入することはありません（同一画像・同一 `grid` 形状でも別キーとして分離されます）。
- **例外時の設定復元**: `resolution_context` は変更前の `student.max_pixels` / `student.min_pixels`（および `processor.image_processor` の同名属性）を保存し、`try ... finally` で正常終了時・例外発生時を問わず必ず元の値へ戻します。`low_max_pixels < min_pixels` の場合も一時的に `min_pixels` をクランプしたうえで必ず復元します。

---

## オプトイン Python API

```python
from jevdistill.h2o_student import H2OStudent
from jevdistill.vision_cascade import CascadeConfig, VisionCascade, predict_with_cascade

student = H2OStudent()  # 既定は高解像度維持（max_pixels=1,638,400）

# 1) 既定ラッパは高解像度維持のまま
plain = VisionCascade(student)  # plain.enabled == False

# 2) 明示オプトイン（h2o_eval.run 互換の prepare/predict と、行単位 predict_row の両方をサポート）
cascade = VisionCascade.opt_in(
    student,
    low_max_pixels=393216,
    min_confidence=0.88,
    min_margin=0.20,
    pre_escalate_fine_text=True,
)
probs, decision = cascade.predict_row(row, use_vision_cache=True)

# 3) 1 回限りの関数呼び出し（既定 enabled=False）
probs, decision = predict_with_cascade(student, row, enabled=True)
```

---

## CLI 使い方

### CPU 模擬検証（既定・実重み/GPU 不使用）

```sh
.venv-h2o/bin/python scripts/check_vision_cascade.py --mode cpu --include-low-only --also-confidence-only
```

### 後日用: 実機 GPU A/B 比較（`train_h2o_student.py` 停止後に実行）

```sh
.venv-h2o/bin/python scripts/check_vision_cascade.py \
  --mode gpu \
  --sets screens,ui32 \
  --thresholds 0.80,0.85,0.88,0.90 \
  --also-confidence-only \
  --include-low-only \
  --out results/vision-cascade-ab.json
```

`--mode gpu` は `train_h2o_student.py` の稼働を検知すると起動を拒否します（`--allow-concurrent` 指定時を除く）。また `data/independent-bench`・`data/incoming`・`hydrogen` 配下のパス指定も拒否します。

---

## CPU 検証結果（2026-12-18 実測）

### 単体テスト（`tests.test_vision_cascade`）

- `.venv-h2o/bin/python -m unittest tests.test_vision_cascade -v`: **12 件成功、0 件失敗、0 件スキップ**（0.94s）
  - 既定高解像度維持、`noul` 並び順復元、確信度/margin/同率エスカレーション、入力限定・タグ非参照、32 px 境界含む小画像スキップ、Stage 1/2 全失敗箇所での設定復元、`h2o_eval` / `ImageRoute` 互換、`mx.cpu` 上で同一 `grid` 時のメモリ/ディスクキャッシュ分離、比較指標計算、CLI ガード。
- `.venv/bin/python -m unittest tests.test_vision_cascade -v`: **9 件成功、3 件スキップ**（`mlx` / `Pillow` 非導入環境のため任意依存テストのみスキップ）。

### CPU CLI 出力（`scripts/check_vision_cascade.py --mode cpu --include-low-only --also-confidence-only`）

- **入力限定事前判定（リーク検査）**:
  - `data/screens-v3/eval.jsonl`（180 問）: 事前高解像度直行 **32 問 (17.8%)**（`fine_text_or_numbers: 16`, `progress_or_gauge: 16`）、タグ/正解除去後と **100% 一致**。
  - `data/ui32/eval.jsonl`（32 問）: 事前高解像度直行 **32 問 (100.0%)**（`fine_text_or_numbers: 32`）、タグ/正解除去後と **100% 一致**。
- **MLX CPU キャッシュ分離・例外復元**:
  - 同一画像・同一 `grid` での 2 段階実行でメモリキャッシュ 2 件・ディスクキャッシュ 2 件へ分離保存、2 回目は `tower_calls=2` のまま `hits=2`、例外発生後も `max_pixels=1638400` へ完全復元。
- **CPU 模擬ベンチ比較（24 問 12 ペア、細字数値・進捗バーでの低解像度過信誤答を含む模擬）**:
  - `low_only` / `conf_only@0.80..0.90`: 細字数値や進捗で高確信誤答が発生し `pair_reg=1..3`, `low_escape=1..3` で `gate=reject`。
  - `hybrid@0.88`（事前直行 + 確信度ゲート）: `acc=1.000`, `pair_acc=1.000`, `pair_reg=0`, `hc_err@0.88=0`, `low_escape=0`, `ece=0.0754`（`base=0.0688`）, `nll=0.0787`, 模擬遅延 p50 `1.88ms` vs `4.84ms`（`x2.57`）, `low_only=58.3%`, `esc=16.7%`, `pre_esc=25.0%` で `gate=pass`。

---

## 未検証事項・注意点

- **入力キーワード判定の限界**: 事前直行は問い文のキーワード規則のみで行うため、問い文に数値・細字の語が無くても画像内に極小文字が隠れているケースは、1 段目の確信度閾値（および `min_margin`）で拾う設計です。
