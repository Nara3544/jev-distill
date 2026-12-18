# 画像 LoRA 融合（施策 2: 推論限定・明示オプトイン）

`H2OStudent` 向けの推論時限定として、画像入力（`pixel_values is not None`）のときだけ LoRA を 8bit 重みへ事前融合した線形層を使い、文字入力（`pixel_values is None`）では元の未改変 8bit 線形層へ完全復元します。

> M5 Air での小規模な動作確認。200ステップ版で日本語15問の確率は一致し、画像4問の回答順位の先頭は変わりませんでした。画像の中央値は1206msから970msになりましたが、ピークメモリが3.35GB増えたため採用は保留です。 以下の模擬テストの数値は実機性能を示しません。

---

## 1. 担当ファイル（新規 4 ファイルのみ）

| ファイル | 役割 |
|---|---|
| `jevdistill/lora_fusion.py` | 推論限定・明示オプトインの画像 LoRA 融合本体（`LoraFusionConfig`, `FusedImageRoute`, `UnfusedImageRoute`, `build_image_route`, `lora_fusion_context`） |
| `scripts/check_lora_fusion.py` | CPU 模擬検証（`--mode cpu`）と実機用 A/B 比較 CLI（`--mode real-ab`） |
| `tests/test_lora_fusion.py` | CPU 模擬モデルによるユニットテスト |
| `LORA_FUSION.md` | 本仕様書 |

既存の `jevdistill/h2o_student.py`、`jevdistill/image_route.py`、`models/`、`vendor/`、教材・評価データ、`.gitignore` は変更していません（`.gitignore` はホワイトリスト方式のため、`LORA_FUSION.md` を追跡する場合は持ち主の判断で `.gitignore` に追記してください）。

---

## 2. 設計要件と安全機構

1. **明示オプトイン**
   - `jevdistill.lora_fusion` を import するだけでは `H2OStudent` / `ImageRoute` の挙動は変わりません。
   - `LoraFusionConfig` の既定値は `enabled=False` です。
   - `FusedImageRoute(student, adapter_dir)` を `enabled=True`（または `LoraFusionConfig(enabled=True)`）なしで呼ぶと `LoraFusionOptInError` で拒否します。
   - `build_image_route(student, adapter_dir)` と `lora_fusion_context(student, adapter_dir)` は既定で未融合ルート（`UnfusedImageRoute`）を返し、`fuse=True` / `enabled=True` を渡したときのみ融合します。
2. **推論限定**
   - `student.model.training` が `True` のときは初期化・`prepare()`・`predict()` をすべて拒否します（`LoraFusionError`）。
   - 推論中に `student.model.training` が `True` へ変更された場合も、元の線形層へ復元してから例外を送出します。
3. **MLX 8bit 再量子化の精度差を前提とした扱い**
   - `dequantize=False`（既定）では `LoRALinear.fuse(dequantize=False)` と同じ式で一時的に逆量子化＋LoRA 加算を行い、`nn.QuantizedLinear.from_linear(..., group_size=64, bits=8, mode="affine")` で 8bit へ再量子化します。
   - このため未融合 LoRA とは微小な数値差（確率差 `max_abs_dp > 0`）が生じます。比較 CLI でも画像出力の `max_abs_dp == 0` は要求せず、確率差分布（`max_abs_dp` / `p95_abs_dp` / `mean_abs_dp` / `argmax_flips`）と退行ゼロ（`screens` / `ui32` / 行・ペア退行 / ECE・NLL・p95 遅延）を別々に評価します。
4. **原本非破壊と文字要求時の完全復元**
   - `models/` と `adapter_dir` のディスクファイルには一切書き込みません。
   - 元の `nn.QuantizedLinear` / `nn.Linear` オブジェクトの `.weight` / `.scales` / `.biases` をインプレース変更せず、融合側は新規モジュールとして保持します。
   - `prep.get("pixel_values") is None`（文字要求）および `restore()` / `close()` / `with` ブロック終了時は、全スロットを元の線形層インスタンスへ差し戻し（`is_base() == True`）、文字出力は元の 8bit 基盤とビット一致（`max_abs_dp == 0.0`）を保ちます。
5. **例外時復元**
   - 融合途中で失敗した場合は中途半端な状態を残さず元スロットへ戻し、一時ディレクトリ・キャッシュ上限を原状復帰して `mx.clear_cache()` を呼びます。
   - 切替中（`_switch_locked`）や `student.predict()` 実行中に例外が起きた場合は、即座に全スロットを元の線形層へ復元してから元の例外を再送出します。
   - 復元自体に失敗した場合は `LoraFusionBrokenError` として壊れた状態を記録し、以後の `prepare()` / `predict()` / `restore()` をすべて拒否します。
6. **追加メモリ対策**
   - **1 モジュール逐次融合＋即 `mx.eval`**: 全 200 モジュールの巨大な遅延グラフを溜めずに 1 モジュールずつ確定・有限性検査し、中間配列を解放します。
   - **未融合 LoRA 重みの即時破棄**（`release_lora_weights=True` 既定）: 融合が完了したモジュールから `lora_a` / `lora_b` を順次解放します（`v3-s4` で約 122 MB 相当）。
   - **定期 `mx.clear_cache()` と任意の上限**（`clear_cache_every=8`, `cache_limit_bytes`）: 融合中のバッファ肥大化を抑え、`close()` 時に `cache_limit_bytes` を元の値へ戻します。
   - **`memory_mode="resident" | "disk"`**:
     - `resident`（既定）: 融合モジュールをメモリに保持し、画像⇔文字切替を属性差し替えのみで高速に行います（200 モジュール全融合時は元の線形層と併存するため、別紙試算で約 +3.6 GB の追加メモリを消費します）。
     - `disk`: 融合した重みを層ごとにプライベートな一時ディレクトリ（`tempfile.TemporaryDirectory`）へ書き出して解放し、文字要求時・`restore()` 時にメモリ上の融合モジュールを破棄して `gc.collect()` + `mx.clear_cache()` を行います（切替ごとにディスク読み込み＋GC オーバーヘッドが発生します）。
7. **基盤・アダプタ照合**
   - `jevdistill.expert_router` の照合ロジックを利用し、`.h2o_revision`、`base_model_dir`、層数、`adapter_config.json`（シンボリックリンク拒否・型・`ALLOWED_LORA_KEYS`）、`adapters.safetensors` ヘッダ（dtype・オフセット重なり・余剰テンソル・`lora_a`/`lora_b` 対・rank・`n_modules`）を検査します。
   - さらに実モデルの各層に対する形状一致と、融合前後の非有限値（NaN / Inf）検査を行います。

---

## 3. 使い方（Python API）

```python
from jevdistill.h2o_student import H2OStudent
from jevdistill.lora_fusion import FusedImageRoute, LoraFusionConfig

student = H2OStudent("models/h2o-lightning-4b-8bit")  # LoRA 未適用の素の基盤
cfg = LoraFusionConfig(
    enabled=True,                 # 明示オプトイン必須
    dequantize=False,             # 8bit 再量子化を維持
    memory_mode="resident",       # 追加メモリを抑える場合は "disk"
    cache_limit_bytes=1 << 30,    # 1 GiB 上限（report.md 推奨）
)

with FusedImageRoute(student, "runs/h2o-student/v3-s4/snapshot-500", config=cfg) as route:
    prep = route.prepare(row)
    probs = route.predict(prep)
```

---

## 4. テスト・検証結果（2026-12-18、CPU のみ）

```sh
cd ~/Desktop/jev-distill
.venv-h2o/bin/python -m unittest tests.test_lora_fusion tests.test_image_route -v
.venv-h2o/bin/python scripts/check_lora_fusion.py --mode cpu --memory-mode resident
.venv-h2o/bin/python scripts/check_lora_fusion.py --mode cpu --memory-mode disk
```

- `tests.test_lora_fusion` + `tests.test_image_route`: **10 件すべて合格**（`Ran 10 tests in 0.823s`）。
  - 明示オプトイン拒否・推論限定強制・基盤/アダプタ不一致拒否・`LoRALinear.fuse(dequantize=False)` とのビット一致・原本非破壊・交互切替での文字完全一致・融合中/切替中/推論中の例外復元・`LoraFusionBrokenError` 停止・`resident`/`disk` 両モード・CLI CPU 模擬・学習稼働ガードを確認済み。
- `scripts/check_lora_fusion.py --mode cpu`（2 層・64 次元・16 問ずつの CPU 小型模擬）:
  - `resident` / `disk` ともに `status: "pass"`、`text_identical_vs_unfused: true`、`text_identical_vs_base: true`、`mock_text max_abs_dp: 0.0`、`mock_images max_abs_dp: 0.007769`（8bit 再量子化差あり・退行 0）。

---

## 5. 実機 A/B 計測 CLI（後日 1 台ずつ実行）

実機では `train_h2o_student.py` が動いていないことを確認したうえで（CLI 自体も稼働中を検知して停止します）、未融合と 8bit 融合を別プロセスで 1 腕ずつ順次計測します。

```sh
cd ~/Desktop/jev-distill
.venv-h2o/bin/python scripts/check_lora_fusion.py \
  --mode real-ab \
  --adapter runs/h2o-student/v3-s4/snapshot-500 \
  --sets screens,ja,ui32 \
  --include-base \
  --cache-limit-gb 1.0 \
  --out results/h2o-lora-fusion-ab.json
```

省メモリ版（`memory_mode="disk"`）を測る場合は `--memory-mode disk` を付け、比較したい場合は `--out` のファイル名を変えて 1 回ずつ実行してください。
