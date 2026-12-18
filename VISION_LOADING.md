# H2OStudent 推論用 言語/視覚分離ロード・ViT 8bit 化（施策 3・施策 5）

言語側の先行読み込みと視覚部分の8bit化を独立に試せます。

> M5 Air での小規模な動作確認。文章2問・画像2問では遅延読み込みだけなら確率差は0でした。さらに8bit化すると視覚重みは667MBから358MBになり、画像の最大確率差は0.000591でした。一括読み込みに比べ初回画像処理は約1.21秒遅くなりました。 以下の模擬テストの数値は実機性能を示しません。

---

## ファイル構成

| ファイル | 役割 |
|---|---|
| `jevdistill/vision_loading.py` | 推論用生成関数 `create_h2o_student`、`LazyVisionH2OStudent`、`VisionLoadingConfig`、`inspect_checkpoint`、`inspect_checkpoint_summary`、`UnsupportedVisionLoadingError` |
| `scripts/check_vision_loading.py` | 実機・ヘッダ検査・CPU 小型模擬の CLI（`inspect` / `mock` / `bench`） |
| `tests/test_vision_loading.py` | CPU 小型模擬によるユニットテスト（9 テスト） |
| `VISION_LOADING.md` | 本ドキュメント |

> **`.gitignore` について**: 既存ファイル不変更の方針により `.gitignore` は編集していません。`jevdistill/vision_loading.py`・`scripts/check_vision_loading.py`・`tests/test_vision_loading.py` は追跡対象ですが、`VISION_LOADING.md` を git に載せる場合は持ち主側で `.gitignore` に `!/VISION_LOADING.md` を追加してください。

---

## 機能と独立切替（施策 3 × 施策 5）

`create_h2o_student(...)` は `H2OStudent` のサブクラス `LazyVisionH2OStudent` を返し、`prepare` / `label_logits` / `predict` / `label_rows` / `h2o_eval.run` / `ImageRoute` と互換性を保ちます。

| 組合せ | `lazy_vision`（施策 3） | `quantize_vision_8bit`（施策 5） | 起動時の挙動 | 画像初回の挙動 |
|---|---|---|---|---|
| 基準相当 | `False` | `False` | LM + BF16 ViT を即時ロード | 既にロード済み |
| 施策 3 のみ | `True`（既定） | `False` | LM のみロード（`vision_tower=None`、ViT 重み未実体化） | `vision_tower` を BF16 で遅延ロード |
| 施策 5 のみ | `False` | `True` | LM + 8bit 線形化 ViT を即時ロード | 既にロード済み |
| 施策 3 + 5 | `True` | `True` | LM のみロード（`vision_tower=None`） | `vision_tower` をロードしつつ線形層のみ 8bit 化 |

### 1. 施策 3: 言語側先行ロード・初回画像ロード・オンデマンド解放

- **選択的 safetensors 読取（ローカル専用）**: `inspect_checkpoint()` で `config.json` と safetensors ヘッダのみを解析し、起動時は `language_model.*` 該当バイト範囲のみを read-only（`"rb"`）で読み込みます。`lazy_vision=True` 時は `VisionModel` を生成せず `model.vision_tower = None` のまま `language_model` のみ `mx.eval` します。
- **初回画像での遅延ロード**: `label_logits`（`pixel_values` 有り時）・`_image_features`・`vision_fingerprint`、および `model.get_input_embeddings` のフックから `ensure_vision_loaded()` が呼ばれ、画像初回でのみ `vision_tower.*` を読み込みます。`prepare()` 段階および文字専用推論では `vision_tower` をロードしません。
- **オンデマンド解放**: `st.unload_vision(clear_vision_cache=True, clear_mlx_cache=True)` で `vision_tower`（および既定ではメモリ内 `_vision_cache`）を破棄し、`gc.collect()` と `mx.clear_cache()` を実行します。解放後も文字推論はそのまま継続でき、次回の画像入力時に再ロードされます。

### 2. 施策 5: 視覚線形層のみ 8bit 量子化（任意）

- `quantize_vision_8bit=True` のとき、`vision_tower` 内の 2D `nn.Linear`（`in_features % vision_group_size == 0`、`blocks.*.attn.{qkv,proj}`, `blocks.*.mlp.linear_fc{1,2}`, `merger.linear_fc{1,2}`）のみを `bits=8, group_size=64, mode="affine"` の `nn.QuantizedLinear` へ変換します。
- `patch_embed.proj`（`nn.Conv3d`）、`pos_embed`（`nn.Embedding`）、`norm1` / `norm2` / `merger.norm`（`nn.LayerNorm`）は量子化せず元の dtype（BF16）を維持します。
- 重みは 1 層ずつ `mx.quantize` + `mx.eval` して元の BF16 テンソル参照を即座に破棄するため、変換中のピークメモリ増大を抑えます。
- `models/h2o-lightning-4b-8bit/model.safetensors` のヘッダ実測では、`language_model` が 924 テンソル・`4,469,513,728` bytes、`vision_tower` が 297 テンソル・`667,028,480` bytes（全 BF16）であり、量子化対象線形層 98 テンソル（`658,505,728` bytes）の 8bit 化により `vision_tower` 合計は約 `358,353,920` bytes（推定）へ縮小します。

### 3. ローカル専用・メモリ・エラー復旧・非対応明示・キャッシュ混同回避

- **ローカル専用**: `local_files_only=False` や存在しない `model_dir` は即座に拒否し、Hugging Face Hub 通信や `snapshot_download` を一切呼び出しません。`AutoProcessor` / `AutoTokenizer` も `local_files_only=True` で読み込みます。
- **MLX キャッシュ上限**: 既定で `mlx_cache_limit_bytes = 1 << 30`（1 GiB）を `mx.set_cache_limit` で設定します（`None` で変更なし）。
- **原子的なエラー復旧**: `ensure_vision_loaded()` はローカル変数上で `VisionModel` のロード・検証・量子化・`mx.eval` を完了してから `self.model.vision_tower` へ代入します。途中で読込失敗や破損が発生しても `self.model.vision_tower` は `None` のまま保たれ、一時配列・MLX キャッシュを解放した上で `vision_load_failures` と `vision_last_error` を記録して例外を送出します。文字推論は継続可能で、原因解消後は再試行で復帰します。
- **非対応時の明示**: `UnsupportedVisionLoadingError` により、`qwen3_5` 以外の `model_type`、`offload_index.json`、`hf_quant_config.json`、`fp8` / `nvfp4` / `mxfp8` / `awq` / `gptq` / `bits=1`、非空 `deepstack_visual_indexes`、8bit/affine 以外の指定、互換性のない事前量子化チェックポイント、線形層欠落（`lazy_vision=False` 時の画像重み無しや `lazy_vision=True` 時の画像入力）を明示的に拒否します。
- **キャッシュ混同回避**: `vision_tower._fp_tag` に `"vision-loading-v1:unquantized"` と `"vision-loading-v1:q8-g64-affine"` の識別子を設定し、`unload_vision()` / `ensure_vision_loaded()` 時に `_vision_fp_cache` を無効化します。`vision_weights_fingerprint()` は重み内容と `_fp_tag` の両方を含むため、メモリ内 `_vision_cache` とディスク `DiskFeatureCache` のいずれでも BF16 と 8bit の特徴キャッシュが混同されません。

---

## Python API 例

```python
from jevdistill.vision_loading import create_h2o_student

# 施策3有効・施策5無効（テキスト先行、画像初回でBF16 ViTロード）
st = create_h2o_student(
    "models/h2o-lightning-4b-8bit",
    lazy_vision=True,
    quantize_vision_8bit=False,
    cache_labels=True,
)

# 文字推論（vision_loaded は False のまま）
p_text = st.predict(st.prepare(text_row))

# 初回画像推論（ここで vision_tower をロード）
p_img = st.predict(st.prepare(image_row), use_vision_cache=True)

# 不要時に vision_tower を解放し、文字推論は維持
st.unload_vision()
print(st.vision_status())
```

---

## CLI 使い方（`scripts/check_vision_loading.py`）

```sh
cd ~/Desktop/jev-distill
PY=.venv-h2o/bin/python

# 1) 実モデルのヘッダ互換検査のみ（重み読込・GPU実行なし）
$PY scripts/check_vision_loading.py inspect --model models/h2o-lightning-4b-8bit

# 2) CPU 小型模擬による全4パターン・キャッシュ分離・エラー復旧の検証
$PY scripts/check_vision_loading.py mock

# 3) 実機計測（単一モード: 起動・文字・初回画像・再使用・解放と再ロード）
$PY scripts/check_vision_loading.py bench \
  --model models/h2o-lightning-4b-8bit \
  --lazy-vision --no-quantize-vision-8bit \
  --cache-labels --use-vision-cache \
  --out results/vision-loading-lazy-bf16.json

# 4) 実機 A/B 比較（独立サブプロセスで各モードの起動〜精度・確率差を計測）
$PY scripts/check_vision_loading.py bench \
  --model models/h2o-lightning-4b-8bit \
  --compare-modes eager_bf16,lazy_bf16,eager_q8,lazy_q8 \
  --text-jsonl data/dev-ja/dev_ja.jsonl --text-limit 20 \
  --screens-jsonl data/screens-v3/eval.jsonl --image-limit 20 \
  --cache-labels --use-vision-cache \
  --out results/vision-loading-ab.json
```

---

## CPU 模擬・ヘッダ検証結果

- `scripts/check_vision_loading.py inspect`: `models/h2o-lightning-4b-8bit` が `supported=true`（`language_tensor_count=924`, `vision_tensor_count=297`, 量子化対象線形層 `98`, 非線形 `8,522,752` bytes, 8bit 化後推定 `358,353,920` bytes）であることを確認。
- `.venv-h2o/bin/python -m unittest -v tests.test_vision_loading`: 9 件すべて CPU（`mx.cpu`）上で通過（4 組合せ、`lazy_bf16` vs `eager_bf16` 確率差 `0.0`、マルチシャードでの視覚シャード未読込確認、BF16/8bit キャッシュ分離、エラー復旧、非対応明示、`h2o_eval`・`ImageRoute`・`bench --compare-modes --cpu` 連携）。
