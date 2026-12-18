# A-1: Qwen3.5 Gated DeltaNet `_invert_unit_lower` ブロック分割 + Custom VJP 高速化

> **注意（実測と推定の区別）**: 本書に記載する実行結果・精度・速度のうち、本作業中に実行したのは **CPU（`mx.cpu`）上の単体・小規模モデル検証のみ** です。実モデル重み読み込みや Apple GPU 実測は、本番学習 `v3-s4` との競合・干渉を避けるため **未実施** であり、実機 GPU での効果に関する記述は **推定** です。

---

## 1. 調査結果（`qwen3_5/gated_delta.py` の学習経路と仕様）

### 1.1 実際の学習経路で `_invert_unit_lower` は使われているか
**使われている（主要経路の一部）。**

1. 学習スクリプト [`scripts/train_h2o_student.py`](scripts/train_h2o_student.py) は `st.model.train()` の状態で [`H2OStudent.label_logits`](jevdistill/h2o_student.py#L304-L335) を呼ぶ。
2. 既定では [`H2OStudent._forward_checkpointed`](jevdistill/h2o_student.py#L337-L363) が言語側 32 層を 1 層ずつ `mx.checkpoint` で包んで実行する（短文省略時は `self.lm.model` が直接実行する）。
3. 全 32 層のうち 24 層（`layer_idx % 4 != 3`）が `Qwen3_5GatedDeltaNet`（`.venv-h2o/lib/python3.12/site-packages/mlx_vlm/models/qwen3_5/language.py` L1232）であり、次の引数で `mlx_vlm.models.qwen3_5.gated_delta.gated_delta_update` を呼ぶ：
   ```python
   out, _ = gated_delta_update(
       q, k, v, a, b, self.A_log, self.dt_bias,
       mask=mask,
       use_kernel=not self.training,
       cache=cache,
   )
   ```
4. 学習時は `self.training == True` なので `use_kernel=False` となる。`gated_delta_update`（`.venv-h2o/lib/python3.12/site-packages/mlx_vlm/models/qwen3_5/gated_delta.py` L587-L595）は `not use_kernel` かつ `q.shape[1] > 1` かつ `g.ndim == 3`（H2O-4B はスカラーゲート `g: [B, T, Hv=32]`）のとき **`gated_delta_chunked`** を呼ぶ。
5. `gated_delta_chunked`（L486）はチャンク長 `C=64` ごとに **`_invert_unit_lower(mx.eye(C, dtype=mx.float32) + A, C)`** を呼び出す。元の実装（L417-L431）は `for i in range(1, C):` の **63 段逐次前進代入ループ** であり、`rows.append(...)` と `mx.concatenate(rows, axis=-2)` と行列積を 63 回直列に積むため、勾配計算時はさらにその 63 段分のグラフを逆辿りする。`grad_checkpoint=True` では各層あたり順伝播と再計算で 2 回走る（24 層 × 2 = 1 問あたり最大 48 回の `_invert_unit_lower` 呼び出し）。

> **使われない関連モジュール・経路との区別**:
> - `mlx_vlm/models/gated_delta.py`（上位パス）は `qwen3_5` からは参照されない。
> - `model.eval()` 時の Metal 推論は `use_kernel=True` → `gated_delta_kernel`（`_gated_delta_kernel_packed` 等）を通るため `_invert_unit_lower` は使われない。
> - `T == 1` の場合は `gated_delta_ops` へ分岐するため影響を受けない。
> - 環境の `mlx==0.32.5` には `mx.fast.gated_delta_update`（Metal / NAX 順伝播・VJP カーネルあり）が存在するが、`mlx-vlm==0.7.12` はこれを使用していない（後述「A-1b 候補」）。

### 1.2 `_invert_unit_lower` の引数・符号・dtype 契約
`.venv-h2o/lib/python3.12/site-packages/mlx_vlm/models/qwen3_5/gated_delta.py` L417-L490 より確認した仕様：

| 項目 | 元実装の仕様 |
|---|---|
| 引数 | `(Tmat: mx.array, C: int)`。`Tmat` の形状は `[..., C, C]`（H2O 4B 学習時は `[B, Hv=32, nC, 64, 64]`、`nC = ceil(T / 64)`）。 |
| 符号 | 呼び出し元（L485-L486）は `A = beta[..., :, None] * dr * KK * strict_lower`、`Tmat = mx.eye(C, dtype=mx.float32) + A`。**正符号 `I + A`**（`I - A` ではない）。 |
| 狭義下三角契約 | 元実装は `X = I` を基底に `Tij = Tmat[..., i:i+1, :i]` のみを参照するため、対角を 1・上三角を 0 とみなして `(I + tril(Tmat, -1))^{-1}` を返す。VJP の勾配も対角・上三角は厳密に 0。 |
| 順伝播 dtype | `mx.eye(C, dtype=mx.float32) + mx.zeros_like(Tmat)` により、`float64` 入力時のみ `float64`、それ以外（`bfloat16` / `float16` / `float32`）は `float32` へ昇格して返却。なお実際の `gated_delta_chunked` 経路では `rc()`（L466-L469）で `q, k, v` が `float32` 化されるため `Tmat` 自体が `float32`。 |
| 逆伝播 dtype | 入力 `Tmat.dtype` に一致。 |

---

## 2. 設計（`jevdistill/delta_fast.py`）

新規モジュール [`jevdistill/delta_fast.py`](jevdistill/delta_fast.py) のみで完結し、**import するだけでは既存挙動を一切変えない明示オプトイン・可逆設計** としています。

### 2.1 再帰的 2x2 ブロック分割（`invert_unit_lower_block`）
単位下三角行列 $L = I + \mathrm{tril}(T, -1)$ をサイズ $s = 1 \to 2 \to 4 \to \dots \to P/2$（$P = 2^{\lceil \log_2 C \rceil}$）でボトムアップに統合します：

$$
\begin{bmatrix} L_{11} & 0 \\ L_{21} & L_{22} \end{bmatrix}^{-1}
=
\begin{bmatrix}
L_{11}^{-1} & 0 \\
-L_{22}^{-1} L_{21} L_{11}^{-1} & L_{22}^{-1}
\end{bmatrix}
$$

- **深さ $\lceil \log_2 C \rceil$ 段（$C=64$ で 6 段・バッチ化行列積 10 回）**: 63 段の逐次 `concat` / `matmul` ループを深さ 6 へ短縮し、各段の対角ブロック群を一括でバッチ化行列積します。
- **非 2 のべき乗・境界サイズ対応**: $C=0, 1$ を特別扱いし、$P \neq C$（例: $C=3, 7, 17, 63, 65$）では右下に単位行列 $I_{P-C}$・非対角 0 を一時パディングして計算後に `[:C, :C]` を切り出します。
- **数値安定性（Neumann 級数との違い）**: 元実装のコメントにある通り、対数深さの Neumann 反復（反復二乗）は非対角成分が $O(1)$（強相関キー）のとき発散・オーバーフローします。本実装は **ブロックガウス消去（直接法）** であるため、全 1 下三角や高条件数行列でも発散しません。

### 2.2 解析的 Custom VJP（`_invert_unit_lower_custom_vjp`）
$Y = (I + \mathrm{tril}(T, -1))^{-1}$ に対する上流勾配 $G = \partial \mathcal{L} / \partial Y$ から、下三角制約つき解析的勾配を直接計算します：

$$
\frac{\partial \mathcal{L}}{\partial T} = \mathrm{tril}\!\left(-Y^T G Y^T,\; -1\right)
$$

- `mx.custom_function` + `.vjp` により、順伝播の 6 段の計算グラフや各段の中間テンソルを逆伝播用に辿る・保持する必要がなくなり、2 回のバッチ化 `matmul`（`-(Yt @ (G @ Yt))`）と `mx.tril(..., -1)` のみで勾配を計算します。
- `mx.linalg.tri_inv` は MLX 0.32.5 で VJP 未実装（`Not implemented for Inverse`）かつ GPU 非対応のため使用せず、MLX コア op のみで構成して CPU・Metal GPU の両方で動作するようにしています。
- 並行タスク「短文バッチ化」で想定される **`B > 1` かつ左/右パディング `mask`** の入力でも、`Tmat` は `[B, Hv, nC, C, C]` のバッチ次元として一括処理でき、全勾配が一致します。

### 2.3 実モデルへの可逆な明示オプトイン API
- `enable_fast_delta(*, use_custom_vjp: bool = True) -> dict`: `mlx_vlm.models.qwen3_5.gated_delta._invert_unit_lower` を明示的に差し替える。初回適用時に元関数をモジュール内へ退避。
- `disable_fast_delta() -> bool`: 元関数へ復元する。
- `fast_delta_context(*, enabled: bool = True, use_custom_vjp: bool = True)`: `with` ブロック内のみ有効化（または一時無効化）し、例外発生時やネスト時も確実に直前の状態へ戻す。
- `is_fast_delta_enabled() -> bool` / `get_fast_delta_status() -> dict`: 副作用なしで現在状態を返す。
- `inspect_model_delta_path(target) -> dict`: `H2OStudent` / `Model` / `LanguageModel` の層構成・学習状態・適用状態を診断する読取専用ヘルパー。

---

## 3. 小規模 CPU 検証・実測結果（`mx.cpu`、重み読み込みなし）

すべて `.venv-h2o/bin/python` かつ `mx.set_default_device(mx.cpu)` 固定で計測しました。

### 3.1 単体テスト（[`tests/test_delta_fast.py`](tests/test_delta_fast.py)）
- 実行コマンド: `.venv-h2o/bin/python -m unittest -v tests/test_delta_fast.py`
- 結果: **16 テストすべて合格**（`Ran 16 tests in 12.474s`、`OK`、スキップ 0）
- カバー範囲:
  - import 副作用ゼロ（別プロセス検証）、`enable`/`disable` 冪等性、`fast_delta_context` ネスト・例外復元、`inspect_model_delta_path`
  - 解析解（`C=2, 3`、符号 `+A` 確認）、境界サイズ `C in (0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65)`、サイズ 0 バッチ `(0, 16, 16)` / `(1, 2, 0, 16, 16)`
  - 対角・上三角無視契約、dtype（`bfloat16` / `float16` / `float32` / `float64`）、`float64` 中央差分との独立勾配一致（`C=8, 17` とも誤差 `< 1e-7`）
  - `gated_delta_chunked` 順伝播・全 6 勾配（`T=2, 17, 63, 64, 65, 131`、および `B=3` 左右パディング混合 `mask`）、`T=1` で呼ばれないこと
  - `models/h2o-lightning-4b-8bit/config.json` 縮小 4 層 `LanguageModel` + 全 `LORA_KEYS_DEFAULT`（`grad_checkpoint=False/True`, `float32`/`bfloat16`, `B=2`, `out_proj` のみ）での損失・LoRA 勾配一致
  - 既存テスト確認: `tests/test_h2o_grad_checkpoint.py` + `tests/test_train_h2o_compat.py` も **8 テストすべて合格（`2.551s`）**

### 3.2 検証スクリプト（[`scripts/check_delta_fast.py`](scripts/check_delta_fast.py) `--mode cpu`）
実行コマンド: `.venv-h2o/bin/python scripts/check_delta_fast.py --mode cpu`（`all_passed: true`）

#### (a) `_invert_unit_lower` 数値安定性（`C=64`, `float32` vs 元実装・`float64 tri_inv`）
| ケース | 順伝播 vs 元実装 (`rel_l2`) | 勾配 vs 元実装 (`rel_l2`) | fast vs `fp64` 真値 (`rel_l2`) |
|---|---|---|---|
| `normal`（正規化キー） | `2.38e-09` | `1.71e-07` | `2.92e-09` |
| `correlated_1e-2`（強相関 $\epsilon=10^{-2}$） | `3.24e-08` | `2.59e-07` | `3.24e-08` |
| `correlated_1e-4`（強相関 $\epsilon=10^{-4}$） | `3.22e-08` | `2.61e-07` | `3.23e-08` |
| `identical_keys`（全 1 下三角） | `0.00e+00` | `1.10e-07` | `0.00e+00` |
| `alternating`（交代符号 $(-1)^{i-j}$） | `0.00e+00` | `1.12e-07` | `0.00e+00` |
| `decay_1e-6`（下限クリップ減衰） | `1.84e-22` | `0.00e+00` | `1.84e-22` |
| `zero_beta`（$\beta=0$） | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `const_-0.2_cond5e4`（$\|T^{-1}\|_F \approx 5.3\times 10^4$） | `6.09e-07` | `3.99e-07` | `1.04e-07`（元 `5.95e-07`） |

#### (b) `gated_delta_chunked` およびミニ `Qwen3.5` 全勾配一致（`bfloat16` 入力 / `float32` ゲート）
- `gated_delta_chunked` (`T37_B1`, `T64_B1`, `T131_B1`, `T100_B3_masked`):
  - 出力 `y` `rel_l2 <= 1.67e-06`、`state` `rel_l2 <= 4.62e-08`
  - 全 6 勾配（`dq, dk, dv, dg, db, dstate`）最大 `rel_l2 = 2.87e-05`（`T100_B3_masked` の `dv`、`bfloat16` 精度内）
- ミニ `Qwen3.5` 4 層（`S=131`, 全 `LORA_KEYS_DEFAULT`）:
  - `grad_checkpoint=False`: `loss_abs_diff = 9.54e-07`, `grad_rel_l2_diff = 2.82e-07`
  - `grad_checkpoint=True`: `loss_abs_diff = 9.54e-07`, `grad_rel_l2_diff = 3.38e-07`

#### (c) CPU 小規模実行時間（`Device(cpu, 0)`、warmup=3, repeats=10、順伝播＋逆伝播）
| 計測対象 | `orig_63loop` 中央値 | `block_autograd` 中央値 | `block_custom_vjp` 中央値 | 高速化倍率 (`custom_vjp`) |
|---|---|---|---|---|
| 単独 `_invert_unit_lower` (`[1, 8, 8, 64, 64]`) | `55.957 ms` | `9.172 ms` (`6.101x`) | `4.116 ms` | **`13.595x`** |
| `gated_delta_chunked` (`B=1, T=512, Hv=8, D=64`) | `107.831 ms` | `46.596 ms` (`2.314x`) | `30.014 ms` | **`3.593x`** |
| ミニ `Qwen3_5` 4 層 (`S=131`, `ckpt=False`) | `59.523 ms` | — | `32.278 ms` | **`1.844x`** |
| ミニ `Qwen3_5` 4 層 (`S=131`, `ckpt=True`) | `73.518 ms` | — | `23.621 ms` | **`3.112x`** |

---

## 4. 実機 GPU での推定効果と不確実性（推定）

1. **実モデルでの想定位置づけ（推定）**:
   - 既存実測 [`results/h2o-grad-checkpoint.json`](results/h2o-grad-checkpoint.json) では 4B モデルのチェックポイント付き 1 問あたりの学習（順＋逆）は `1.2s`（153 tok）〜`3.72s`（609 tok）を要している。
   - 実モデル（`hidden_size=2560`, 8bit 逆量子化線形層, Full Attention 8 層, MLP 32 層）では、`gated_delta_chunked` 以外の演算比重がミニモデルより大きく、`gated_delta_chunked` 内にも `K @ K^T` や `nC` チャンク状態スキャンが残る。そのため **全体ステップ時間での高速化率は CPU 小規模計測（1.84x〜3.11x）より小さくなる見込み（推定）**。
   - 一方で、チャンク長 64 の 63 段逐次グラフ構築（`grad_checkpoint=True` 時 24 層×2 = 48 回/問）を 6 段＋2 行列積 VJP へ減らせるため、特に短〜中文（150〜600 tok）やグラフ構築・ディスパッチ律速が大きい場面、および並行の短文バッチ化（`B>1`）でバッチ全体の並列度が上がる場合に改善が期待できる（推定）。
2. **実機 A/B で確かめるべき不確実性**:
   - Metal GPU 上では「`block_custom_vjp` が `block_autograd` より確実に速いか（あるいは MLX グラフコンパイラの融合差があるか）」。そのため `--include-autograd` オプションで両方を測れるようにしてある。
   - 実 8bit 重み＋`bfloat16`＋`grad_checkpoint=True` での勾配一致度（`grad_rel_l2_diff`）および `mlx_peak_gb` / `phys_footprint_peak_gb`。

---

## 5. 後日用の実機 GPU A/B 検証手順

**注意**: 本番学習 `train_h2o_student.py`（`v3-s4` 等）が稼働中は実行しないこと（`scripts/check_delta_fast.py --mode real-ab` は `pgrep -f train_h2o_student.py` で稼働を検知すると起動を拒否する）。

### ステップ 1: 稼働中プロセスがないことを確認
```bash
cd ~/Desktop/jev-distill
pgrep -fl train_h2o_student.py || echo "No training running"
```

### ステップ 2: CPU テストでコードの健全性を確認（任意）
```bash
.venv-h2o/bin/python -m unittest -v tests/test_delta_fast.py
```

### ステップ 3: 実機 GPU A/B 計測を実行（オフライン・重み無変更）
```bash
.venv-h2o/bin/python scripts/check_delta_fast.py \
  --mode real-ab \
  --include-autograd \
  --abort-gb 19.0 \
  --cache-limit-gb 2.0 \
  --out results/h2o-delta-fast-ab.json
```
- 既定で文字（150, 450, 620, 1000 tok）と画像（500, 900, 1650 tok）の各 1 問について `baseline`（元の 63 段ループ）と `block_custom_vjp` / `block_autograd` を同一入力・同一 LoRA 重みで計測し、最後に `model.eval()` 推論確率一致（`eval_parity`）も確認します。
- 各ケースで `mlx_peak_gb > 19.0` に達した場合は残りの重いケースを自動スキップして安全終了します。

### ステップ 4: 採否基準（推奨）
1. **精度一致**: 学習時 `loss_abs_diff < 1e-4`、`grad_rel_l2_diff < 1e-3`、`eval_parity.max_prob_abs_diff == 0.0`。
2. **メモリ安全**: `mlx_peak_gb`・`footprint_gb` がベースライン以下または許容範囲内（`+0.3GB` 以内かつ `20GB` 未満）。
3. **実効速度**: テキスト・画像の主要トークン帯で `speedup` が安定して有意（例: `>= 1.05x` 以上）。効果が誤差範囲（`< 1.03x`）なら導入を見送り、下のロールバックまたは A-1b へ進む。

### ステップ 5: 実モデル学習（将来の統合例）とロールバック
- **将来 `scripts/train_h2o_student.py` へ統合する場合の例**（今回は既存ファイル未編集）:
  `--fast-delta` 引数（既定 `False`）を追加して `FINGERPRINT_EXCLUDE_ARGS` へ登録し、学習ループを `with fast_delta_context(enabled=a.fast_delta):` で囲む（あるいは `dev_eval()` 中は `enabled=False`、いずれにせよ `eval()` 時はカーネル分岐のため影響しない）。
- **ロールバック**:
  - 実行時: `disable_fast_delta()` を呼ぶか `--fast-delta` を外すだけで即座に元の 63 段実装へ戻る。
  - コード撤去: 新規 4 ファイル（`jevdistill/delta_fast.py`, `scripts/check_delta_fast.py`, `tests/test_delta_fast.py`, `DELTA_FAST.md`）を削除するだけでリポジトリの他ファイルは無傷のまま完全復元できる。

---

## 6. 今後の別アプローチ候補（A-1b: `mx.fast.gated_delta_update`）
今回の調査で、環境の `mlx==0.32.5` には **`mx.fast.gated_delta_update`**（`mlx/include/mlx/backend/metal/kernels/gated_delta_update*.h` および NAX 版・VJP 版を含む）が組み込まれており、CPU 簡易確認では順伝播・逆伝播とも動作することを確認しました。
`mlx-vlm==0.7.12` の `qwen3_5/gated_delta.py` が使っている手書き `gated_delta_chunked` ではなく、`mx.fast.gated_delta_update` を学習経路へ適用できるかは、A-1 の実機 A/B 計測後に必要であれば別課題（A-1b）として検討する価値があります（M5 Apple GPU での VJP 対応有無・数値誤差・メモリ消費の実機検証が必要）。
