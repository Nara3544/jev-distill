# 単一プロセス・オンデマンド推論（施策 1: `ondemand`）

必要なときだけ H2O を読み込み、連続した要求では同じモデルと画像特徴を再利用します。

M5 Air の H2O 8bit で文章1問と同じ画像への質問2種類を試しました。画像特徴の再利用による確率差は0でした。待機時間を3秒に設定し、5秒後に解放と再読み込みを確認しました。接頭辞の再利用では最大0.000474の差が出たため、試す場合だけ `--prefix-cache-entries 2` を指定してください。

## 画像解像度

標準では送信・削除・承認・ボタンなどの操作語や細かい数値、進捗表示などを検出すると高解像度を使います。その他は低解像度から試し、確信度が0.88未満などの場合は再判定します。語句による判定には見落としがあり得ます。重要な操作で常に高解像度を使う場合は `predict --fixed-resolution` または `OnDemandConfig(adaptive_resolution=False)` を指定してください。処理経路は `cache.resolution_stage` に記録します。LoRA の登録・選択設定は変わりません。

## 担当ファイル

| ファイル | 役割 |
|---|---|
| [jevdistill/ondemand.py](jevdistill/ondemand.py) | `OnDemandConfig`, `OnDemandEngine`, `PrefixCache`, ローカル画像検証、`expert_router` 接続 |
| [scripts/ondemand.py](scripts/ondemand.py) | 常駐不要の JSONL CLI（`route` / `predict`） |
| [tests/test_ondemand.py](tests/test_ondemand.py) | オフライン CPU モック試験（純 Python + `mx.cpu` 合成 `Qwen3_5` 試験） |
| [ONDEMAND.md](ONDEMAND.md) | 仕様・使い方・テスト・GPU 実機検証手順 |

既存のコード（`h2o_student.py`, `expert_router.py`, `.gitignore` 等）は変更していません。`.gitignore` が許可リスト方式のため、`ONDEMAND.md` を git 管理に含める場合は持ち主側で `.gitignore` への追記を判断してください。

## 設計の要点

1. **単一プロセス・遅延ロード・将来のモデル生成関数注入**
   - `OnDemandEngine(...)` の生成時点ではモデルを読み込まず、初回 `predict()` / `warmup()` で初めて生成します。
   - `student_factory` と `backend_factory` を外から注入でき、将来のモデル生成方式（例: 視覚塔の遅延ロードや融合済み 8bit LoRA）へ `ondemand.py` を書き換えずに差し替えられます。
2. **文章・ローカル画像の定型確率（one-way）**
   - 入力の `images` はローカル実在ファイルのみを許可し、`http://`, `https://`, `data:`, `file://` 等は `OnDemandInputError` で拒否します。
   - 出力確率 `p` は `unpermute(..., prep["perm"])` により入力行の `options` 順（`noul` の `["false", "true"]` 等を含む）へ揃えて返します。
3. **連続要求の再利用と単発 `cache=None` 経路**
   - `cache_labels=True` を既定にし、ラベル行の float32 逆量子化結果を再利用します。
   - `vision_cache_count=256`, `vision_cache_bytes=256 MiB` を既定に、`H2OStudent._vision_cache` で画像特徴を上限付き再利用します。
   - `PrefixCache`（既定 `prefix_cache_entries=0`, `prefix_cache_bytes=256 MiB`, `prefix_min_tokens=256`）を有効にすると、`KVCache` + `ArraysCache` の接頭辞スナップショットをテキスト・画像の双方で再利用します。
     - H2O 形式のプロンプトは `\nquestion:` 直前（画像トークン＋`record:` の末尾）を初回スナップショット位置として自動検出し、2 問目から即座にヒットさせます（構造検出できない場合は直前プロンプトとの最長共通接頭辞にフォールバック）。
     - キーは `(adapter_key, image_key, grid)` で分離するため、別画像や `ExpertRouter` の LoRA 切り替え時に前状態の誤再利用は起きません。
   - 単発要求（`reuse_prefix=False` / `--single-shot`、または接頭辞を保存・利用せず `n_tokens <= prefill_chunk` の場合）は `lm.model(..., cache=None)` で実行し、`make_cache()` 確保を省略します。
4. **MLX 再利用キャッシュ・アイドル解放・終了・競合保護**
   - モデル読み込み時に `mx.set_cache_limit(1 << 30)`（既定 1 GiB）を設定します（`--mlx-cache-limit-mib` で変更可）。
   - `idle_unload_s`（既定 90 秒、`0` で無効）経過で `ExpertRouter` 復元・各種キャッシュ破棄・`gc.collect()`・`mx.clear_cache()` を実行し、次の要求で自動再ロードします。
   - `unload()` は即時解放、`close()`（または `with OnDemandEngine(...) as eng:`）は解放後に新規推論を `OnDemandClosed` で拒否します。
   - スレッド競合は `RLock` と `BoundedSemaphore(max_pending)`（超過時は即 `OnDemandBusy`）で保護し、`model.training=True` 時も拒否します。CLI の実機 GPU 読み込み時は `train_h2o_student.py` 稼働の有無も確認します（`--allow-during-training` で解除）。

## 使い方（JSONL CLI）

```sh
cd ~/Desktop/jev-distill

# 1) モデルを読まずに入力形式・ローカル画像・expert_router 選択を確認
.venv/bin/python scripts/ondemand.py route --input rows.jsonl [--state-dir expert_router_state]

# 2) オンデマンド推論（バッチ JSONL）
.venv-h2o/bin/python scripts/ondemand.py predict \
  --input rows.jsonl --load-model \
  [--state-dir expert_router_state] \
  [--mlx-cache-limit-mib 1024] [--idle-unload-s 90]

# 3) 常駐不要の標準入力 JSONL パイプ（1 行ごとに即 flush、EOF で自動解放・終了）
printf '%s\n' \
  '{"cmd":"ping"}' \
  '{"id":"q1","type":"noul","state":"受信メール: ...","question":"対応が必要か","options":["false","true"]}' \
  '{"cmd":"unload"}' | \
  .venv-h2o/bin/python scripts/ondemand.py predict --input - --load-model --cpu
```

`--single-shot` を付けると接頭辞保存を無効化し、`cache=None` 単発経路で実行します。

## オフライン CPU 模擬テスト

```sh
cd ~/Desktop/jev-distill

# MLX なし環境（2 件の MLX CPU 試験はスキップ）
.venv/bin/python -m unittest tests.test_ondemand -v

# MLX あり環境（mx.cpu 上で小型合成 Qwen3_5 モデル＋LoRALinear 試験も実行）
.venv-h2o/bin/python -m unittest tests.test_ondemand -v

# 既存関連テスト
.venv-h2o/bin/python -m unittest tests.test_expert_router tests.test_h2o_student_cache tests.test_h2o_prompt -v
```

## GPU 実機試験の手順

実行前に学習プロセスが動いていないことを確認してください（動いていれば CLI が自動停止します）。

1. **動作確認（同一画像 3 問連続・文字・`1 GiB` キャッシュ上限・解放確認）**
   ```sh
   cd ~/Desktop/jev-distill
   # 検証用の短時間 JSONL を /tmp 等に用意して --stats 付きで実行
   .venv-h2o/bin/python scripts/ondemand.py predict \
     --input /path/to/probe_3q.jsonl --load-model --stats \
     --mlx-cache-limit-mib 1024 --idle-unload-s 60
   ```
   確認項目:
   - 同じ画像の2問目以降で `cache.vision_hit == true` を確認します。既定では `cache.prefix_hit` は false です。
   - `stderr` の `status` で `mlx_cache_limit_bytes == 1073741824` であること。

2. **A/B 試験（`report.md` §5 順 1: 精度一致と高速化・メモリ）**
   - **A（基準）**: `--single-shot --no-vision-cache --no-cache-labels`（または `H2OStudent` 既定）
   - **B（施策 1）**: 既定設定（`--mlx-cache-limit-mib 1024`, `vision_cache`, `cache_labels` 有効）
   - **C（単発 `cache=None` 比較）**: 単発質問のみで `--single-shot` vs `make_cache()`（既存 `h2o_student`）
   - 合否目安（`report.md` §5）:
     - 出力確率の最大差 `max_abs_dp <= 1e-4`（理想は `<= 1e-6`）
     - `screens-v3` 1 画像 3 問連続の合計遅延短縮、`phys_footprint` 最大値 `<= 8 GB`
     - `unload()` 後にプロセス RSS / `phys_footprint` が解放されること
