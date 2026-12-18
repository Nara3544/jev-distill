# A-2 短文マイクロバッチ化（TEXT_BATCH）

H2O-Lightning-4B（MLX 8bit LoRA 蒸留）で、1 学習ステップ内に選ばれた**短い文字問だけ**を右パディングでまとめて前向き・逆伝播し、ステップ時間を短縮するための明示オプトイン機能。

- 担当モジュール: `jevdistill/text_batch.py`
- 学習組込: `scripts/train_h2o_student.py`（既定無効・旧再開互換）
- 検証スクリプト: `scripts/check_text_batch.py`（CPU 検証 / 後日 GPU A/B 比較）
- 単体テスト: `tests/test_text_batch.py`

---

## 1. オプトイン方針・既定無変更・旧再開互換

- **既定は無効（`--text-batch-size 1`）**: フラグを付けない限り従来と 1 問ずつの計算経路・ログ形式が完全に同一。
- **再開指紋との互換性**: `scripts/train_h2o_student.py` の `FINGERPRINT_EXCLUDE_ARGS` に `--text-batch-*` の 4 引数を追加しているため、A-2 を有効にしても `build_fingerprint` の `train_args` は既定値および `runs/h2o-student/v3-s4/fingerprint.json` と一致し、既存のチェックポイントからの `--resume` 互換性を損なわない。
- **非対象入力の保全**: 画像を含む問い（`pixel_values is not None`）および長文（`n_tokens > --text-batch-max-tokens`）は一切まとめず、従来通り 1 件ずつ処理する。

### CLI オプション（`scripts/train_h2o_student.py`）

| オプション | 既定値 | 意味 |
|---|---|---|
| `--text-batch-size` | `1` | 1 マイクロバッチに含める最大問数。`1` で無効、`2` 以上で有効 |
| `--text-batch-max-tokens` | `256` | バッチ化対象にする文字問のトークン長上限（画像とこれ超えの文字問は常に逐次） |
| `--text-batch-max-padded-tokens` | `1024` | 1 マイクロバッチのパディング後総トークン数 `B * S_pad` の上限（`0` で無制限） |
| `--text-batch-max-pad-ratio` | `1.5` | 1 マイクロバッチの `(B * S_pad) / 実トークン合計` 上限（`0.0` で無制限、`1.0` 以上） |

有効時は `step` ログへ `text_batch`（`batches`, `batched_items`, `singleton_items`, `real_tokens`, `padded_tokens`, `pad_ratio`, `max_padded_tokens_seen`, `max_batch_size_seen`）を記録する（無効時は出力しない）。

---

## 2. 設計と数学的等価性

### 2.1 抽出順と再現性
- ステップ内の `draw(step, j)` ループ・`with_ref`・`st.prepare`・`limit_for`・`skipped_long` 判定は一切変更しない。
- `n`（採用総数）が `grad_accum` に達するまで同じ順番で抽出し、画像と長文は抽出したその場で従来の `run_single` を実行する。
- 短文（`pixel_values is None` かつ `1 <= n_tokens <= --text-batch-max-tokens`）だけを `short_texts` に集め、`pack_short_text_batches` で `(n_tokens, 元の出現順)` の安定ソート後に greedy パッキングする。同じ `--seed`・同じステップで常に同一のバッチ分割になる。
- 1 件しか組めないシングルトン（または単独で `--text-batch-max-padded-tokens` を超える 1 件）はバッチ化せず `run_single` へ回す。

### 2.2 右パディング・位置・因果性・実末尾抽出
- `resolve_pad_token_id` が埋め込み語彙範囲内の安全なパディング ID（`pad_token_id` → `eos_token_id` → `0`）を選ぶ。
- `collate_text_batch` が各行を右側へ `S_pad = max(L_i)` までパディングし、以下を構築する:
  - `input_ids`: `(B, S_pad)` `int32`
  - `valid_mask`: `(B, S_pad)` `bool_`（`0 <= t < L_i` のみ `True`）
  - `position_ids`: `(3, B, S_pad)` contiguous `int32`（有効トークンは `0..L_i-1`、パディング位置は `0`）
  - `last_indices`: `(B,)` `int32`（各行の実末尾 `L_i - 1`）
- **Full Attention（8 層）**: `create_attention_mask(emb, None)` による `"causal"` マスクを使用。各行の位置 `t < L_i` は `<= t < L_i` のみを参照し、右側のパディング位置を一切見ない。CPU 実行時は `mx.default_device() != mx.gpu` を判定して純 MLX の `position_embeddings` を事前計算し、Metal カーネルを呼ばない。
- **Gated DeltaNet（24 層）**: `has_padding=True` のとき `mask=batch.valid_mask` を標準インターフェースで渡す。`Qwen3_5GatedDeltaNet.__call__` によりパディング位置は `mixed_qkv=0, g=1, beta=0` となり状態更新が止まり、因果 conv1d とも合わせて実トークン部 `0..L_i-1` に影響しない。並行開発中の A-1（`jevdistill/delta_fast.py`）も同じ層呼び出し契約の内側で動作するため独立に併用できる。
- **実末尾読み出し**: `hl = h[mx.arange(B), batch.last_indices].astype(mx.float32)` により、パディング末尾 `h[:, -1]` ではなく各行固有の実末尾 `L_i - 1` のみを取り出す。

### 2.3 選択肢・重み・勾配正規化・非有限検査
- マイクロバッチ内で行ごとに異なる選択肢数（2 択・4 択・5 択・8 択など）、型温度（`choice=0.75` / `noul=0.8`）、種別重み（`teacher`: `kl_teacher + gold_ce * ce_gold`、`replay`: `ref_w * kl_ref`）をそのまま維持する。同じ `label_key` の選択肢埋め込み行だけはバッチ内で再利用する。
- バッチ全体の損失は各行の損失の**和** $\sum_{i \in \text{mb}} \ell_i$ とし、`TextBatchRunner.value_and_grad` がその勾配和 $\sum_{i \in \text{mb}} \nabla_\theta \ell_i$ を返す。ステップ末尾で `grads = grads / n`（画像・長文・単体短文を含むステップ内の全採用件数 `n` で除算）を行うため、重み・勾配正規化ともに逐次実行と数学的に等価。
- `flag_fn=guard.flag` を `mx.eval` に相乗りさせたうえで `NonFiniteGuard.check_batch` を呼び、質問ごとの損失有限性とバッチ勾配和の有限性を更新前に検査する。

### 2.4 メモリ上限と A-3 併用時の安全制御
- パッキング段階で `B <= --text-batch-size`、`B * S_pad <= --text-batch-max-padded-tokens`、`B * S_pad <= --text-batch-max-pad-ratio * sum(L_i)` を同時に強制する。
- `should_checkpoint_text_batch` は A-3（`--grad-checkpoint-skip-text-tokens`）が有効な場合でも、単体長ではなく **バッチのパディング後総トークン数 `B * S_pad > skip`** で勾配チェックポイント省略可否を判定する。総トークンが閾値を超えれば自動的に層ごとの再計算を有効化する。

---

## 3. 検証結果（実測と推定の区別）

### 実測（CPU 小規模検証・重み読み込みなし・GPU 未使用）

`models/h2o-lightning-4b-8bit/config.json` を縮小した 4 層 Qwen3.5（線形注意 3 層 + 全注意 1 層、全 3 種の層へ LoRA 装着、`mx.set_default_device(mx.cpu)`、Metal カーネル呼出禁止ガード付き）での実測結果:

1. **単体テスト一式**（`.venv-h2o/bin/python -m unittest -v tests/test_text_batch.py tests/test_train_h2o_compat.py tests/test_train_guard.py tests/test_h2o_grad_checkpoint.py tests/test_h2o_prompt.py`）:
   - **33 件中 33 件 pass**（12.226 秒）。うち `tests/test_text_batch.py` 9 件すべて pass、`metal_kernel_calls == 0`。
   - 検証済み項目: 設定・パッキング上限検証、ソート順決定性、画像拒否、CLI 既定値と `v3-s4` 指紋互換、GPU 同時実行ガード、`collate_text_batch`、fp32（`grad_checkpoint=True/False`、チャンク境界 64 を跨ぐ `[7, 19, 64, 73]`、異選択肢数・`noul`/`choice`・`teacher`/`replay` 混在）、`bfloat16` 有限性と整合性、パディング値不変性・因果性・行間非干渉・実末尾抽出、混在 8 件ステップ＋AdamW 更新一致、境界長 `[1, 1]`・`[1, 17]`・`[16, 16, 16]`、A-3 併用時の `B * S_pad` 判定、`NonFiniteGuard.check_batch` 連携。

2. **CPU 数値検証スクリプト**（`.venv-h2o/bin/python scripts/check_text_batch.py --mode cpu`）:
   - `metal_kernel_calls`: `0`、`passed`: `true`
   - `batch_vs_seq`（長さ `[7, 19, 64, 73]`, `B=4, S_pad=73, real=163, padded=292`）:
     - `grad_checkpoint=True`: `max_logit_abs_diff = 2.74e-06`、`max_per_item_loss_abs_diff = 2.38e-07`、`total_loss_abs_diff = 2.38e-07`、`grad_rel_l2_diff = 9.71e-06`、`grad_max_abs_diff = 6.22e-05`
     - `grad_checkpoint=False`: `max_logit_abs_diff = 2.74e-06`、`max_per_item_loss_abs_diff = 2.38e-07`、`total_loss_abs_diff = 2.38e-07`、`grad_rel_l2_diff = 9.70e-06`、`grad_max_abs_diff = 6.22e-05`
   - `mixed_step`（短文 5 + 長文 1 + 画像 2、バッチ構成 `[4, 1]`、`pad_ratio=1.1818`）:
     - `mean_loss_abs_diff = 1.43e-07`、`grad_norm_abs_diff = 1.10e-05`、`grad_rel_l2_diff = 3.20e-06`、`updated_param_max_abs_diff = 1.92e-06`
   - 境界条件（`len_1_1` / `len_1_17` / `equal_16`）:
     - `max_loss_abs_diff <= 7.75e-07`、`grad_rel_l2_diff <= 3.30e-06`

### 推定（実機 GPU での見込み・未実測）

> **注意**: 稼働中の `v3-s4` と競合させないため、実機 4B 8bit モデル＋GPU での実測は未実施。以下は既存計測（`results/h2o-grad-checkpoint.json`・`results/h2o-grad-checkpoint-long.json`・`results/s4-a3.json`）および `data/v2/train.jsonl` の文長分布からの**推定**。

- **対象割合（推定）**: 現行 `v3-s4` の `--sources` 対象 12,090 問の文字長 p90 は 259 文字であり、多くの文字問（`teacher` + `replay`、全体 mix の 80%）が `--text-batch-max-tokens 256` 以下に収まると見込まれる。
- **メモリ（推定）**: `grad_checkpoint=True` の実機単独計測では、538 トークンで MLX peak `6.53 GB`（footprint `8.02 GB`）、1,007 トークンで MLX peak `7.22 GB`（footprint `9.17 GB`）だった。そのため `--text-batch-max-padded-tokens 1024`（かつ `grad_checkpoint=True`）に抑えれば、バッチ化に伴うアクティベーション増加は 1,000 トークン単独時と同程度（MLX peak 7〜9 GB 前後、20 GB 上限内）に収まる見込み。ただし `B * S_pad` の一括処理により逆伝播時の一時テンソルが増える可能性があり、実機計測が必須。
- **速度（推定）**: 99〜189 トークンの短文 1 問は勾配再計算ありで 1.2〜2.6 秒/問。`batch_size=2〜4` で前向き・逆伝播のカーネル起動と重み読み込み回数をまとめることで文字問区間の 1.3〜2.0 倍程度の高速化が期待できる一方、Gated DeltaNet の chunked scan 計算量自体は `B * S_pad` に比例するため、過剰なパディングを避ける `--text-batch-max-pad-ratio 1.5` の調整が効いてくる見込み。

---

## 4. 後日 GPU で実測する A/B 手順

**必ず現在稼働中の `v3-s4` 学習プロセスが完全に停止・終了した後に実行する。**（`scripts/check_text_batch.py --mode gpu` は `train_h2o_student.py` の稼働を検知すると安全のため自動停止する。）

### 手順 1: `v3-s4` の停止確認
```bash
pgrep -fl train_h2o_student.py
```
何も出力されないことを確認してから次へ進む。

### 手順 2: 実機 8bit モデルでの A/B 比較
```bash
cd ~/Desktop/jev-distill
.venv-h2o/bin/python scripts/check_text_batch.py \
  --mode gpu \
  --batch-sizes 2,4 \
  --max-tokens 256 \
  --max-padded-tokens 1024 \
  --max-pad-ratio 1.5 \
  --steps 5 \
  --warmup-steps 1 \
  --out results/h2o-text-batch-ab.json
```

確認する指標（`results/h2o-text-batch-ab.json`）:
1. `grad_rel_l2_diff` / `loss_abs_diff`: 逐次（`batch_size=1`）に対して十分小さいこと（bfloat16 経路のため目安 `< 1e-2` 程度、異常な乖離がないこと）。
2. `speedup` / `s_per_step`: 1 ステップあたりの実効時間短縮。
3. `mlx_peak_gb` / `footprint_gb`: `footprint_gb` が安全上限（`20.0 GB`）に対して十分な余裕（目安 14〜15 GB 以下、少なくとも `+0.3 GB` 以上の逸脱や swap が起きない範囲）に収まること。

必要であれば A-3 との併用候補も同様に比較できる:
```bash
.venv-h2o/bin/python scripts/check_text_batch.py \
  --mode gpu \
  --batch-sizes 2,4 \
  --max-tokens 256 \
  --max-padded-tokens 768 \
  --skip-text-tokens 200 \
  --out results/h2o-text-batch-a3-ab.json
```

### 手順 3: 本番・試験学習でのオプトイン実行（確認後）
A/B 実測で安全・高速が確認できたパラメータで実行する。既存ランからの `--resume` もそのまま互換。
```bash
.venv-h2o/bin/python scripts/train_h2o_student.py \
  --name <run-name> \
  --sources aqua,cmexam,commonsenseqa,mathqa,medmcqa,qasc,winogrande \
  --text-batch-size 4 \
  --text-batch-max-tokens 256 \
  --text-batch-max-padded-tokens 1024 \
  --text-batch-max-pad-ratio 1.5
```
