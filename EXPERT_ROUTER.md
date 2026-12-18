# 専門 LoRA ルーター（expert_router）

1 つの H2O 基盤（`models/h2o-lightning-4b-8bit`）に、専門 LoRA（`image` 画像・`operation` 操作・`ja` 日本語）を登録します。入力ごとに 1 つだけ選んで推論し、選べないときは元モデルで答えます。仕組みは `jevdistill/image_route.py` と同じで、基盤の重みは共有し、LoRA を入れる線形層だけを差し替えます。

> **実測と推定の区別**: 本書の数値は、CPU のモックと合成ファイル、既存 JSONL の文字だけを使って測ったものです。H2O の実重みの読み込み、GPU、実 LoRA での推論、学習は、本番学習 `v3-s4` に干渉しないよう **一度も実行していません**。実モデルでの切り替え時間や精度は未確認です。

## 利用中のメモリ管理

ルーターは常駐不要です。同じプロセスで連続して判断するときだけ、読み込んだ基盤と LoRA を再利用できます。プロセス終了後も登録情報はディスクに残ります。無操作時の自動終了は今後の検証項目です。

## ファイル

| ファイル | 役割 |
|---|---|
| `jevdistill/expert_router.py` | 登録簿、候補の検査、選択の規則、推論の切り替え（`ExpertRouter`）、MLX 用の `MLXBackend` |
| `scripts/expert_router.py` | CLI。`predict` 以外はモデルを読み込まない |
| `tests/test_expert_router.py` | CPU のモックによるテスト。MLX があれば、小さな偽モデルで LoRA の掛け外しも確かめる |
| `expert_router_state/`（既定） | 登録簿の置き場。`registry.json`、`history.jsonl`、`store/<sha256>/` が入る |

既存のファイル（`image_route.py`、`h2o_student.py`、`.gitignore` など）は変更していません。ただし `.gitignore` は許可した名前だけを通す方式なので、**この `EXPERT_ROUTER.md` は今のままでは git に載りません**。載せるには、`.gitignore` に `!/EXPERT_ROUTER.md` を足すかどうかを持ち主が決めてください。`expert_router_state/` は無視されたままで構いません。

## 選択の規則（入力ごとに 1 つだけ）

選択に使う欄は、`images`、`state`、`question`、`options`、`q.instructions`、`q.criteria` だけです。正解・教師分布・評価タグは**読みません**。読まない欄の例は `gold`、`target`、`ref`、`values`、`tag`、`source`、`family`、`template`、`id`、`split`、`ui32` などです。行の中に `task` や `expert` という欄があっても使いません。明示タスクは呼び出し側の引数で渡します。

1. **明示タスク**（`task=` 引数、CLI の `--task`、または `{"task": ..., "row": {...}}` という包み）
   - `image` / `operation` / `ja`: その専門が有効ならそれを使い、未登録なら元モデルで答えます。
   - `base`: 元モデルで答えます。
   - それ以外の名前: 未登録として元モデルで答えます（`unregistered:<名前>`）。
   - `image` を指定しても画像が無い入力には掛けず、元モデルで答えます（`incompatible:image_expert_needs_image`）。image_route と同じ方針です。
2. **自動選択**（明示タスクが無いとき）

| 画像 | 問いに操作語 | 日本語 | 結果 | reason |
|---|---|---|---|---|
| あり | なし | – | image | `auto:image_present` |
| あり | あり | – | **元モデル**（曖昧） | `ambiguous:image+operation` |
| なし | あり | – | operation | `auto:operation_words` |
| なし | なし | はい | ja | `auto:japanese_text` |
| なし | なし | いいえ | 元モデル | `no_match` / `no_match:empty` |

- 「問いに操作語」は、`question` と `q.instructions` だけで判定します。状況文の「入力してください」（メール本文など）では操作扱いにしません。語は UI の文脈があるものに絞っています（クリック、タップ、押す、押して、スクロール、入力欄、`click … button` など）。一般語の「操作」「press」は対象外です。
- 「日本語」は、かなが 2 字以上あり、文字のうち かな＋漢字 の割合が 0.5 以上のときです。中国語の文（かなが無い）は日本語にしません。
- 画像と操作語が両方あるときは、既定で元モデルにします。`prefer=("operation","image")`（CLI では `--prefer operation,image`）を渡したときだけ、その順で選びます。
- 選んだ専門が未登録のとき、または読み込みに失敗したとき（sha256 の不一致・メモリ上限・形の不一致）は、元モデルで答えます。`Decision.reason` に理由が入ります（`unregistered:…`、`load_failed:…`）。

## 候補の受け取りと承認

自動改善担当が渡すのは次の JSON だけです。余分な欄、`status` が `candidate` 以外のもの、相対パス、`..` を含むパス、大文字の sha256 は拒みます。

```json
{"schema_version":1,"expert":"image|operation|ja","adapter_dir":"/絶対パス","adapter_sha256":"<adapters.safetensors の sha256>","status":"candidate"}
```

`submit` は次を行いますが、**有効化はしません**。

1. `adapter_dir` の `adapters.safetensors` と `adapter_config.json` が通常のファイルか確かめます（シンボリックリンクは拒否）。
2. 2 つのファイルを `store/<sha256>/` に写しながら sha256 を計算し、候補の値と照らします。写しなので、元の場所が後で書き換わっても影響しません。
3. 互換性を検査します（下記）。
4. `status: candidate` として登録し、`history.jsonl` に `submit` を追記します。同じ専門・同じ sha256 の候補をもう一度出しても、2 つ目は登録しません。

有効化は、人が `approve` で sha256 の全 64 桁を打ち込んだときだけです。承認の時点で写しの sha256 と互換性をもう一度確かめます。

### 互換性とハッシュの検査（submit・approve・rollback・推論での読み込みのたびに行う）

- `adapters.safetensors` の sha256 と `adapter_config.json` の sha256 が登録どおりか。
- `adapter_config.json` の `base_revision` が基盤の `.h2o_revision` と一致し、`base_model_dir` が基盤の相対パスと一致するか。
- `lora.keys` が `h2o_student.LORA_KEYS_DEFAULT` に含まれるか（一致はテストで確かめています）。また、`lora.layers` が基盤の層数（32）未満か。
- safetensors の見出しだけを読み、次を確かめます（重みは読みません）。
  - dtype、形、位置が矛盾しない。テンソルどうしが重ならない。
  - テンソル名がすべて `language_model.model.layers.N.<key>.lora_a|lora_b` である。
  - `lora_a` と `lora_b` がそろっている。
  - rank が設定と一致し、層の数が `n_modules` と一致する。
- `MLXBackend.load` では、さらに基盤の実際の線形層と形が合うか、余分なテンソルが無いかを確かめます。

## 履歴とロールバック

- `registry.json` は、専門ごとに `active`（有効版）と `stack`（戻し先）を持ちます。書き込みは、ファイルロック（`flock`）をかけ、一時ファイルを `os.replace` で置き換えて行います。そのたびに `generation` が 1 増えます。
- `history.jsonl` は追記だけです。記録する出来事は `init`、`submit`、`approve`、`reject`、`rollback`、`deactivate` です。
- `approve`: それまでの有効版を `stack` に積みます。
- `rollback EXPERT`: `stack` の一番上へ戻します。`--to ID` を付けると、承認済みの任意の版へ戻します。戻す先も sha256 と互換性を検査し直し、失敗したら何も変えません。
- `deactivate EXPERT`: その専門を外して元モデルで答えるようにします。外した版は `stack` に積むので、`rollback` で戻せます。
- 推論中のルーターは、要求ごとに登録簿の `generation` を見ます。変わっていれば、有効でなくなった LoRA をメモリから外します。再起動は要りません。

## 推論（ExpertRouter）

```python
from jevdistill.h2o_student import H2OStudent
from jevdistill import expert_router as er

reg = er.Registry("expert_router_state")
student = H2OStudent()                      # LoRA を足していない素の基盤を渡す
with er.ExpertRouter(er.MLXBackend(student), reg,
                     max_resident_bytes=512 << 20, max_resident=3, max_pending=16) as router:
    probs, decision = router.predict(row)                  # 自動選択
    probs, decision = router.predict(row, task="ja")       # 明示タスク
```

- **単一の基盤**: 専門ごとの `LoRALinear` は、基盤の同じ線形層（8bit の重み）を共有します。メモリに増えるのは LoRA の `lora_a` と `lora_b` だけです。
- **並行要求**: 推論は 1 本ずつです（基盤が 1 つなので内部の lock で順番に処理）。待てる数は `max_pending` までで、超えると即座に `RouterBusy` を返します。選択は、受け付けた時点の登録簿の写しで決めます。
- **メモリ上限**: メモリに保持する LoRA の合計を `max_resident_bytes` 以下、個数を `max_resident` 以下に保ちます。超えるときは、最も長く使っていない LoRA から外します。1 つで上限を超える LoRA は読み込まず、元モデルで答えます。submit で受け付ける大きさの上限は `Registry(max_adapter_bytes=1 GiB)` です。
- **安全な復元**: 切り替えの途中で失敗したら、全層を元の線形層に戻します（`is_base()` で確かめる）。戻せなかったときは `RouterBroken` を返し、以後の推論を拒みます。`restore()` または `with` の終わりで、全層を元に戻して LoRA を捨てます。`model.training` が True のときは推論を拒みます。
- 読み込みの直前に、保管庫の写しの sha256 を確かめてから `mx.load` します。保管庫は本ツール専用の置き場なので、確かめてから読み込むまでの間に書き換わる余地は小さいと見ていますが、ゼロではありません。

## 手順（CLI）

```sh
cd ~/Desktop/jev-distill
PY=.venv/bin/python   # route など、モデルを読まないコマンドは MLX が無い環境でも動く

# 1) 登録簿を作る（.h2o_revision と config.json だけを読む。重みは読まない）
$PY scripts/expert_router.py init

# 2) 自動改善担当の候補を受け取る（有効化はしない）
$PY scripts/expert_router.py submit /path/to/candidate.json
$PY scripts/expert_router.py list
$PY scripts/expert_router.py show image-xxxxxxxxxxxx

# 3) 人が評価結果を確かめてから、明示的に承認する（sha256 の全桁を打ち込む）
$PY scripts/expert_router.py approve image-xxxxxxxxxxxx --approver NAME --confirm-sha256 <64桁>
#    見送る場合
$PY scripts/expert_router.py reject  image-xxxxxxxxxxxx --approver NAME --reason "..."

# 4) 選択だけを確かめる（モデルは読まない）
$PY scripts/expert_router.py route --input rows.jsonl [--task ja] [--prefer operation,image]

# 5) 戻す・外す・履歴・検査
$PY scripts/expert_router.py rollback image --approver NAME [--to ID]
$PY scripts/expert_router.py deactivate image --approver NAME
$PY scripts/expert_router.py history --expert image
$PY scripts/expert_router.py verify          # 全版の sha256 と互換性を検査し直す（NG があれば終了コード 1）

# 6) 実推論（H2O の重みを読み込む。本番学習と同時には動かさないこと）
.venv-h2o/bin/python scripts/expert_router.py predict --input rows.jsonl --load-model [--cpu]
```

`--state-dir` で置き場を変えられます。自動改善担当には `submit` だけを使わせ、`approve`・`rollback`・`deactivate` は人が実行します。CLI は、承認した人が本当に人間かまでは確かめられません。区別できるのは「sha256 の全桁を打ち込む」という明示の操作と、履歴に残る `by` だけです。

## テスト

```sh
.venv/bin/python -m unittest tests.test_expert_router -v      # MLX なし（1 件を飛ばす）
.venv-h2o/bin/python -m unittest tests.test_expert_router -v  # MLX の小さな偽モデルの試験も CPU で行う
```

テストで確かめている内容は次のとおりです。

- 候補 JSON の厳密な検査。
- sha256 の不一致、版違い、未知の層、余分なテンソル、層の数の違い、シンボリックリンクの拒否。
- 受け取っただけでは有効にならないこと。承認に全桁が必要なこと。
- 保管庫の写しを壊したときの検出と、元モデルへのフォールバック。
- 履歴の順番とロールバック、外すこと（deactivate）、戻す先の再検査。
- 並行の submit と並行の推論（同時に 1 本だけ、結果が選んだ専門と一致）と、`RouterBusy`。
- メモリ上限と LRU での追い出し。
- 切り替え失敗からの復元と、復元できないときの停止。
- 正解やタグを変えても選択が変わらないこと。
- CLI の一連の流れ。
- MLX の偽モデルでの出力の変化と、元の出力への完全な復元。

## 実測（2026-12-18、CPU のみ、`nice -n 19`）

| 項目 | 結果 |
|---|---|
| `tests.test_expert_router` | 28 件成功（`.venv-h2o`、MLX の CPU 偽モデル試験を含む、約 1〜3 秒）。`.venv` では 28 件成功・1 件スキップ（約 0.4 秒） |
| テスト全体（`.venv`、`unittest discover`） | 260 件実行、失敗 0、スキップ 71（共有作業で他のテストが増えている途中の値） |
| 選択の時間（`select`、既存 JSONL） | 1 行あたり約 40〜130 µs。長文が多い `jeval` では約 2.5 ms |
| ルーターの上乗せ（偽の推論部、毎回切り替え） | 1 要求あたり約 92 µs（2000 要求） |
| 合成 LoRA 72 MB（rank 16、32 層 × MLP 3 種、定数の値）の CLI 操作 | `submit`（写し＋sha256＋検査）、`approve`、`verify` とも、Python の起動を含めて約 0.15 秒 |

選択の分布（既存 JSONL の文字だけで判定。画像は開いていない）：

| データ | 行数 | 結果 |
|---|---:|---|
| `data/dev-ja/dev_ja.jsonl` | 69 | ja 69 |
| `data/screens-v3/eval.jsonl` | 180 | image 164、曖昧で元モデル 16（「押すべきボタンの位置を答える」型） |
| `data/ui32/eval.jsonl` | 32 | image 32 |
| `data/val.jsonl` | 2287 | 元モデル 2287（英語の文字問） |
| `data/jeval.jsonl` | 11257 | 元モデル 11185、ja 71、operation 1（英文の本文中の語による誤検出） |

どのデータでも、選択に使う欄だけを残した行と元の行とで、選択がすべて一致しました（ラベルの欄が選択に効いていないことの確認）。

操作語の一覧は、上の JSONL の**問いの文字**を見て、誤検出（「press a lever」「遺伝子操作」「押せる状態か」など）を減らすように一度直しました。正解やタグは見ていません。ただし、評価用の入力の文字を見て調整した点には注意してください。

## 制約・未実施

- 実モデル（H2O の 8bit 重み）での `MLXBackend` は動かしていません。確かめたのは、mlx_vlm の `LoRALinear` を使った 4×4 の偽モデルでの動作だけです。実モデルでの切り替え時間、メモリ、出力が `load_adapters` の結果と一致するかは、本番学習の後に `predict --load-model` で確かめる必要があります。
- 自動選択は規則（キーワードと文字の種類）だけで行います。学習した分類器は使っていません。英文の本文に UI の語が出ると、操作の誤検出が起きます（jeval で 1 件）。画像と操作が両方ある問いは、既定で元モデルにします。
- 専門ごとの性能の良し悪しは、このルーターでは判断しません（承認する人が `check_image_route.py` などの結果を見て決めます）。
- `.gitignore` は変更していないので、この文書は git に載りません。commit と push もしていません。
- 外部との通信、ダウンロード、インストール、GPU、学習、サーバーの起動は行っていません。Jev と Gemini Decision は教師として使っておらず、Hydrogen のデータには触れていません。
