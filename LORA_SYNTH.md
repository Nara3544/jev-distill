# lora-synth: H2O-Lightning-4B 専門 LoRA 向けのローカル教材の自動生成

自作の合成画面・合成文章とルールから正解を決め、H2O-Lightning-4B の専門 LoRA 用の教材（train / dev / eval）を作る。
ダウンロード・インストール・学習・GPU・外部 API・課金・サーバーを使わない。Jev / Gemini Decision / 教師モデルの出力も使わない。

## 6 分野と目標配分

| 分野 | 中身 | 形式 | 目標（train 行） | ひな形 |
|---|---|---|---|---|
| screen（画面認識） | 進捗 99/100 と 100/100、小さい文字の状態、ボタンの有効・無効、表の未承認の行 | 画像 | 10,000 | sc_progress_count, sc_button_state, sc_small_status, sc_table_status |
| action（操作判断） | 待機・再試行・成功して次へ・中止して知らせる、二重送信 | 画像 | 10,000 | ac_status_action, ac_resubmit_ok |
| ja_business（日本語業務判断） | 否定（二重否定・撤回を含む）、例外（ただし・除き・限り）、対象外、例外つきの振り分け | 文字 | 20,000 | jb_exception_rule, jb_negation_request, jb_except_target, jb_route_choice |
| deadline（数値期限） | 締切の時刻（その時刻を含む）、営業日、以上・超える・未満、回数の上限、最も早い期限 | 文字 | 10,000 | dl_submit_time, dl_business_days, dl_threshold, dl_count_limit, dl_earliest |
| safety（安全判断） | 似たドメインへの送信、取り消せない削除の範囲違い、パスワード等を聞かれる、文書に紛れた指示 | 文字 | 5,000 | sf_external_send, sf_destructive, sf_credential, sf_injection |
| state_change（状態変化） | 操作の前後 2 枚で変わった項目、保存済みになったか、設定が反映されたか | 画像 2 枚 | 5,000 | st_field_changed, st_saved, st_toggle_applied |

`--scale` は目標配分に掛ける倍率（既定 0.004 = 小規模）。`--train-rows screen=200,...` で分野ごとに上書きできる。

## 原則

- **正解（gold）はルールで決まる。** 各ひな形は判定に効く値 `facts` を作り、正解は `truth(facts, shared)` という純粋関数で計算する（文章・画像は facts から描く）。検査では行に残した `rule`（shared / facts / polarity / structure）から正解を計算し直し、`gold` と一致することを確かめる。
- **正解ラベルと教師確率を分ける。**
  - `gold` … ルールの正解（one-hot）。評価と学習の正解。
  - `target` … 教師の確率分布の欄。**生成時は常に null**（教師モデルを使わないため）。
  - `rule_soft` … gold を eps=0.03 だけ平らにした分布（ラベル平滑化）。モデルの教師確率ではない。`export --text-target rule_soft` のときだけ `target` に写し、`target_kind: "rule_soft"` を付ける。`target` が入っているのに `target_kind` が無い行は検査で誤りにする。
  - `label_source: "rule"`。
- **近似対照ペア。** 1 組 2 問。同じ族・同じ名前や日付・同じ背景のまま、判定に効く 1 か所だけを変えて正解を反転させる。画像の組は state と問いが完全に同じで画像だけが違う（文字だけでは当てられない）。文字の組は問いと選択肢が同じで、本文の 1 か所（否定の形、例外に当たるか、境界の 1 分・1 円、ドメインの 1 文字など）だけが違う。
- **問題族単位の隔離。** 族 = ひな形 × 文面の枠（シナリオ・言い回し・表示様式など）。族の鍵のハッシュ順に、各ひな形の族の約 2 割を eval、1 割を dev、残りを train に固定で割り当てる（族は分割をまたがない）。例外は dev 専用のひな形（`dev_only`）で、1 つのひな形が 1 族になり、全部が dev に入る（「dev だけを広げた版」）。さらに、数字を 0 にそろえた本文の骨格（`family_keys`）が分割をまたがないこと、内容の鍵（`content_keys`: 本文・画素のハッシュ）が組をまたいで重ならないことを確かめる。eval は train / dev で使わない書体（ヒラギノ丸ゴ）を半分の組で使う（screens-v3 と同じ方針）。
- **評価の固定。** 乱数は (seed, 分割, ひな形) ごとに独立で、eval → dev → train の順に作る。eval は train の件数にも、ほかの分野を作るかどうかにも、出力先の場所にも左右されない。`eval_lock.json`（行の中身の sha256〔画像は出力先からの相対パス〕、画像のバイト列の sha256、生成コードの sha256）で確かめる。
- **偏り対策。**
  - choice の正解の位置は組ごとに順に回す（画面上の位置とは独立に選択肢を並べ替える）。
  - noul は組の中で true / false が 1 問ずつ。問いの向き（「〜してよいか」と否定の「〜しなくてよいか」）も組ごとに選ぶ。
  - 色: バーの色・状態の点の色は正解と独立に選ぶか、意味の色を使わない様式（neutral / none）を混ぜる。有効でも灰色のボタン（副ボタン）と、無効でも灰色でないボタン（薄い色・枠だけ）を入れる。
  - 文字: 否定語（ない・不要・除）が正解を決めないように、「忘れないでください」「必要がないわけではない」「撤回します。やはりお願いします」など否定語を含んでも答えが肯定の形を混ぜる。自社ドメインにも数字を含むものを入れ、「数字があれば偽物」の近道を作らない。削除の件数の大小だけで止める判断にならないようにする。
  - 検査（`bias_report`）: 正解位置の分布、noul の true の割合、記録した手がかり（`cues`）と文字の特徴（否定語・「ただし」・組で長い方）だけで当てる決定則の正答率を、多数派の正答率と比べる（差が 0.15 を超え、行数が 24 以上なら警告）。

## ファイル

| ファイル | 役割 |
|---|---|
| `jevdistill/synth_core.py` | 登録・乱数・族の割り当て・組の作成・正解ベクトル・鍵・全体の生成・manifest・検査・偏り・既存評価との重なり |
| `jevdistill/synth_text.py` | 文字のひな形（ja_business / deadline / safety）。標準ライブラリだけ |
| `jevdistill/synth_screens.py` | 画像のひな形（screen / action / state_change）。screens-v3 の Canvas・配色・書体を共通で使う。Pillow が要る |
| `jevdistill/synth_devonly_text.py`, `jevdistill/synth_devonly_screens.py` | dev 専用の問題族（安全判断 9、画像 25） |
| `jevdistill/synth_devonly.py` | dev だけを広げた版の検査（元の分割との一致・族どうしの違い・既存データとの重なり・族の数） |
| `jevdistill/synth_score.py` | 予測の採点、train の誤答・過信の抽出、類題、学習の経路への書き出し、学習側の分け方と shim での互換確認 |
| `scripts/make_lora_synth.py` | CLI（generate / check / devcheck / score / remedial / export / baseline） |
| `scripts/predict_lora_synth.py` | H2O（元の 8bit か LoRA）で、予測と出どころの記録（`<予測>.prov.json`。`IMPROVEMENT_CYCLE.md` を参照）を書く。**MLX でモデルを読む（GPU）。今回は動かしていない** |
| `tests/test_lora_synth.py`, `tests/test_synth_devonly.py` | テスト（CPU だけ、一時フォルダだけに書く） |

出力（例 `data/lora-synth/v1-small/`）: `train.jsonl`, `dev.jsonl`, `eval.jsonl`, `<split>/*.png`, `manifest.json`, `eval_lock.json`, `check_report.json`。
中身のあるフォルダには書かない（隣の作業フォルダで全部を作ってから差し替える。`--replace` のときだけ旧フォルダを `<out>.old-<時刻>` に退避）。

## 行の形式

画像（screens-v3 と同じ。`train_h2o_student.py --screens` / `eval_h2o_student.py --screens` がそのまま読む）:
`id, pair_id, images（ROOT からの相対）, image_sha256, state, q（shim の問い）, type, gold（shim の順）, family, family_keys, content_keys, font, heldout_template, eval_tags, layout`

文字（data/v2 と同じ共通形式。`--train` / `--dev-ja` がそのまま読む）:
`id, pair_id, type, state, question, options（noul は ["true","false"]）, option_keys（choice）, gold（options の順）, target, source="lora_synth", group_id（= 族。学習側の族単位の分け方がこれでつながる）, family_keys, content_keys`

共通の追加: `domain, template, split, family, rule, rule_soft, label_source, cues, eval_tags`。類題には `remedial_of, remedial_reason, remedial_round`。

## 手順

```sh
# 1) 生成（小規模）
.venv-h2o/bin/python scripts/make_lora_synth.py generate --out data/lora-synth/v1-small --scale 0.004
#    分野をしぼる・件数を指定する
.venv-h2o/bin/python scripts/make_lora_synth.py generate --out data/lora-synth/ja-only --domains ja_business,deadline \
    --train-rows ja_business=2000,deadline=1000

# 2) 検査（重複・正解の整合・族の分離・対照・偏り、既存の評価セットとの重なり、eval の固定）
.venv-h2o/bin/python scripts/make_lora_synth.py check --data data/lora-synth/v1-small --existing heavy \
    --expect-eval-lock data/lora-synth/v1-small/eval_lock.json --out results/lora-synth-check.json

# 3) 学習の経路へ書き出し（既存の教材を先頭に連結。元のファイルは読むだけ）＋互換確認
.venv-h2o/bin/python scripts/make_lora_synth.py export --data data/lora-synth/v1-small \
    --out data/lora-synth/v1-small-export --with-base --compat

# 4) 予測（GPU。学習が止まっているときだけ）→ 採点 → train の誤答・過信を書き出し
.venv-h2o/bin/python scripts/predict_lora_synth.py --data data/lora-synth/v1-small --splits train,eval --out results/ls-pred-base.jsonl
.venv-h2o/bin/python scripts/make_lora_synth.py score --data data/lora-synth/v1-small --pred results/ls-pred-base.jsonl \
    --out results/ls-score-base.json --mistakes-out data/lora-synth/v1-small/mistakes-r1.jsonl

# 5) 類題（train の誤答・過信だけから。同じひな形・族・構造で、名前・数字・背景が新しい組）
.venv-h2o/bin/python scripts/make_lora_synth.py remedial --data data/lora-synth/v1-small \
    --mistakes data/lora-synth/v1-small/mistakes-r1.jsonl --round 1 --per-item 2
#    → data/lora-synth/v1-small/remedial-r1/train.jsonl。export の --extra-train で教材に足す
```

予測ファイルは `{"id", "p"}`（p は行の並び）、`h2o_eval.run` の戻り（`{"row": {...}, "p"}`）、`{"id", "answer"}` のどれでもよい。予測が無い問いは誤答として数える。過信 = 誤答で最大の確率が `--overconf`（既定 0.8）以上。

## 学習への接続

`export` の出力を `train_h2o_student.py` に渡す（既存のファイル・既存の run は変えない。教材が変わるので **新しい `--name`** で始める。`--resume` は指紋の違いで拒否される）。

```sh
E=data/lora-synth/v1-small-export
.venv-h2o/bin/python scripts/train_h2o_student.py --name ls1-<名前> \
    --train $E/text_train.jsonl --licenses $E/licenses.json \
    --screens $E/screens_train.jsonl --screens-dev $E/screens_dev.jsonl --dev-ja $E/dev_ja.jsonl \
    --sources aqua,cmexam,commonsenseqa,mathqa,medmcqa,qasc,winogrande,lora_synth
```

- 文字: `text_train.jsonl` は v2 train ＋ 生成した train（`target` = `rule_soft`）。生成行は `source=lora_synth` で、export が書く `licenses.json`（元の写し＋ `lora_synth: tier ok`）で許諾の絞り込みを通る。`--sources` を使う場合は `lora_synth` を足す。teacher の損失は KL(rule_soft‖p) + 0.1·CE(gold)、つまりラベル平滑化つきの正解への合わせ込みになる（教師モデルの蒸留ではない）。
- 画像: `screens_train.jsonl` は screens-v3 train ＋ 生成した画像の train。image の損失（CE(gold) ＋ 元の H2O の確率への KL）でそのまま使われる（元の H2O の確率 `ref` は学習の始めに GPU で作られる）。
- dev: `screens_dev.jsonl`（screens-v3 dev ＋ 生成 dev）、`dev_ja.jsonl`（既存 dev-ja ＋ 生成した文字の dev）。best 選びの基準が変わる。
- 評価: 生成した eval は学習にも best 選びにも使わない。画像は `eval_h2o_student.py --sets screens --screens $E/screens_eval.jsonl`（白紙対照・ペア正答率つき）、文字は `predict_lora_synth.py` → `make_lora_synth.py score`。
- `--mix` の配分（teacher=0.6, replay=0.2, image=0.2）は変えていない。生成した教材の比率を上げたいときは件数か `--mix` で調整する。

## 制約（このシステムがしないこと）

- ダウンロード・パッケージのインストール・外部 API・課金・サーバーの起動をしない。ネットワークに出ない。
- 学習・GPU・モデルの読み込みをしない（`predict_lora_synth.py` だけは MLX で読む。学習中は動かさない）。
- 既存のデータ（data/v2, data/screens-v3, data/ui32, data/dev-ja, licenses.json）と runs/・models/ を変えない。読むだけ（export は写しを新しいフォルダに書く）。本番 shim は `h2o_prompt.load_shim` で読むだけ（バイトコードも書かない）。
- Jev / Gemini Decision の出力を教師にしない。人名・会社・ドメインは架空（ドメインは予約済みの `.example`）。
- 書体は macOS 同梱のヒラギノ。生成した画像は社内の評価・学習用で、外へ配らない。
- 外部の有志コードは使っていない（Pillow は既存の .venv-h2o のもの。描画は既存の scripts/make_screen_pairs.py の Canvas を import）。

## 今回の実測（2026-12-18、seed 20261218、scale 0.004、eval 6 組・dev 3 組／ひな形）

- `data/lora-synth/v1-small`: train 240 / dev 132 / eval 264 行（22 ひな形、族 train 119 / dev 43 / eval 86、画像 train 119 / dev 69 / eval 136 枚）。
  分野別 train: screen 40, action 40, ja_business 80, deadline 40, safety 20, state_change 20（目標配分の比 2:2:4:2:1:1）。
- 検査: 誤り 0・警告 0。既存の評価セット（screens-v3 eval/dev、ui32、dev-ja、ja15、v2 の val / val_kl / jeval）との重なり 0。
  別の場所・別の train 件数（scale 0.001）で作り直しても eval_lock が一致。
- 大きめの試作（scratch、学習用には書いていない）: 文字 3 分野を目標配分どおり 35,000 行（2 万/1 万/5 千）作り、誤り 0・警告 0。
  手がかり・否定語・「ただし」・問いの向きだけの決定則は多数派から +0.006 以内、組で長い方が true の割合 0.496、正解位置は均等。
  画像を含む 4,800 行の試作でも、色・ボタンの灰色・表の行位置の決定則は多数派から +0.07 以内。
- export（`--with-base --compat`）: 生成した文字 train 140 行のうち teacher 128・replay 12・保留 0、画像 train 100 行はすべて image、
  画像 dev 54 行。生成した 636 行すべてで本番 shim の問いとラベル数が作れた（トークナイザ・重みは読まない）。
- 先頭の選択肢を 0.9 で選ぶ決定則（モデルではない）: 正答率 0.44〜0.45、ペア正答率 0.0（位置の近道では通らない）。
  これを使って score → mistakes → remedial を一巡させ、120 組の類題ができ、元データと合わせた検査で誤り 0。

## dev だけを広げた版（v2-small、2026-12-18）

image と operation の dev は独立な族が 11 しかなく、改善サイクルの選抜（20 族以上）に届かなかった。
`data/lora-synth/v2-small` は、v1-small に **dev 専用の問題族を 34 足した版**。どちらの専門も 28 族になる。

- train 240 行・eval 264 行・元の dev 132 行は v1-small と同じ（行の中身と画像の sha256 が全行一致。行に書かれた画像の置き場所だけが違う）。
  `v1-small/eval_lock.json` の行と画像の指紋とも一致する。足したのは dev の 204 行（34 族 × 3 組 × 2 問）だけ。
- 1 ひな形 = 1 族 = 1 つの判定の規則。名前・数字・言い回しだけを変えたものは別の族に数えない。
- train / eval / 類題では作れない（`PairBuilder` と `check_rows` が止める）。`generate` の既定（`--dev-only-pairs 0`）の出力も変わらない。
- 正解は規則から計算する。教師モデル・外部教材・過去の train の文は使っていない。

```sh
.venv-h2o/bin/python scripts/make_lora_synth.py generate --out data/lora-synth/v2-small --scale 0.004 --dev-only-pairs 3
.venv-h2o/bin/python scripts/make_lora_synth.py devcheck --data data/lora-synth/v2-small --base data/lora-synth/v1-small
```

| 専門 | 分野 | 族 | 判定の規則 |
|---|---|---|---|
| image | screen | `dx_sc_analog_clock` | 長針と短針の角度から時刻を読む |
| image | screen | `dx_sc_breadcrumb_parent` | 階層の道すじの表示から、現在地の 1 つ上を読む |
| image | screen | `dx_sc_filter_match` | 対象の項目が、選ばれた絞り込みの条件をすべて満たすか（論理積） |
| image | screen | `dx_sc_gantt_overlap` | 工程表の 2 本の帯の期間に共通の週があるか（区間の重なり） |
| image | screen | `dx_sc_matrix_cell` | ○×表で、指定された行と列の交点を読む |
| image | screen | `dx_sc_org_parent` | 図の線をたどって、つながっている 1 つ上の人を読む |
| image | screen | `dx_sc_seat_aisle` | 座席図の位置関係から、空席のうち通路に面したものを選ぶ |
| image | screen | `dx_sc_sort_column` | 見出しの▲▼と並び順から、並べ替えの基準の列を読む |
| image | screen | `dx_sc_window_front` | 重なりの隠れ方から、最前面のウィンドウを読む |
| image | state_change | `dx_st_card_lane` | 指定された札が移った先の列を、板の上の位置で読む |
| image | state_change | `dx_st_count_trend` | 指定された数の増減の向きを、2 枚の数字の大小で決める |
| image | state_change | `dx_st_duty_swap` | 2 枚の表を照らし、互いに入れ替わった 2 か所の組を見つける |
| image | state_change | `dx_st_elapsed` | 2 枚に写った時刻の差を計算する（時をまたぐ引き算） |
| image | state_change | `dx_st_item_removed` | 2 枚の一覧の差から、消えた項目を見つける |
| image | state_change | `dx_st_move_direction` | 図の上の印の位置を比べ、動いた向きを答える |
| image | state_change | `dx_st_new_message` | 2 枚目で増えた発言を見つけ、その書き手を読む |
| image | state_change | `dx_st_rank_up` | 2 枚の並び順を比べ、順番が繰り上がった項目を見つける |
| operation | action | `dx_ac_blocked_by_dialog` | 前面の窓が後ろの操作をふさいでいるか、邪魔をしない案内か |
| operation | action | `dx_ac_page_jump` | 見えている番号の範囲と目的の番号を比べ、進む・戻る・開くを選ぶ |
| operation | action | `dx_ac_posting_identity` | 依頼された名義と、いま選ばれている名義が同じか |
| operation | action | `dx_ac_quantity_steps` | 目標の数と今の数の差から、押すボタンと回数を決める |
| operation | action | `dx_ac_recovery_path` | 画面に残っている手がかりから、優先順に使える復旧の手段を選ぶ |
| operation | action | `dx_ac_size_budget` | 今の合計に足しても上限以内か（足し算と境界） |
| operation | action | `dx_ac_sorting_rule` | 届いた物の種類を読み、対応表を引いて行き先を決める |
| operation | action | `dx_ac_typing_target` | 枠の強調と縦棒から、キー入力を受ける欄を決める（赤い注意書きは無関係） |
| operation | safety | `dx_sf_backup_fresh` | 控えの時刻が最後の書き込みより後か（やり直せる状態か） |
| operation | safety | `dx_sf_double_ext` | いちばん後ろの拡張子がプログラムのものか（二重の拡張子の見分け） |
| operation | safety | `dx_sf_environment` | 接続先が練習用か、または命令が読むだけか（環境と命令の組み合わせ） |
| operation | safety | `dx_sf_least_privilege` | 頼む仕事ができる権限のうち、いちばん弱いものを選ぶ |
| operation | safety | `dx_sf_lockout_steps` | 3 つの安全の手順がすべて済んでいるか（けがの防止） |
| operation | safety | `dx_sf_purpose_consent` | 使う目的が、本人の同意した目的に入っているか（目的外の利用） |
| operation | safety | `dx_sf_retention` | 作成日から保存年数が満了しているか（日付の加算） |
| operation | safety | `dx_sf_self_approval` | 承認者が承認できる人の一覧にあり、申請者本人ではないか（職務の分離） |
| operation | safety | `dx_sf_small_cell` | すべての区分の人数が、公開の下限以上か（個人の特定の防止） |

検査の結果（`results/lora-synth-v2-devcheck.json`、`results/lora-synth-v2-check.json`）:

- 誤り 0・警告 0。別の場所・別の train 件数で作り直しても、eval と dev は同じ。
- 既存データ（jsonl 26 本 94,572 行、画像 3,443 枚）との本文・画像・鍵・id の一致は 0。16 文字の断片の共有も 0。
- 34 族の判定の関数はすべて別。問いの文の似かたは最大 0.585（上限 0.75。名前と数字は伏せて比較）。
- 安全判断の 9 族は、問題文だけを読む別実装で 540 問を解いて全問一致。画像の 25 族は、規則の単体テストと抜き取りの目視で確かめた。
- 多めに作った 1,632 行でも、正解位置・手がかりの偏りの警告は 0。

限界:

- モデルではまだ解かせていない。難しさと、元のモデルがすでに解ける割合は分からない。
- 画像の族は 1 つの描画部品（Canvas・書体・配色）を共有する。「独立な族」は、組・族・本文の骨格を共有しないという意味。
- 足した族は train に無い問い方なので、学習した問い方だけの改善では正答率が上がりにくい。
- `export` は dev 専用の行も `screens_dev.jsonl` / `dev_ja.jsonl` に書く。改善サイクルの比較に使うなら、同じ行を best 選びに渡さない
  （サイクルの計画は既存の screens-v3 dev / dev-ja だけを使う）。

## 未検証・既知の限界

- H2O での予測・学習の効果は未測定（GPU・学習は今回の範囲外）。`predict_lora_synth.py` は偽の生徒でしか試していない。
- 画像の問いのトークン数は processor では未測定。画素数からの見積もり（32 px 四方で 1 トークン）では画像部分が最大 1,200・中央値 672 で、
  文字を足しても `--max-image-tokens 1700` に収まる見込み。
- 画像の分野を目標配分（2.5 万行）で作る試験はしていない。実測（学習と並行、nice 10）は約 60 ms/枚・約 31 KB/枚なので、
  2.5 万行で約 2.8 万枚・30 分前後・1 GB 弱を見込む。
- ひな形と語彙は手書きで、族の数はひな形あたり 9〜64。大規模にすると族ごとの繰り返しが増える（名前・数字・背景は変わるが文型は同じ）。
- 「お知らせに書かれた条件だけで判断する」型の問い（jb_except_target）は、常識的な例外と規則の文字どおりの読みがずれる場合がある（問いの文にその旨を書いている）。
- 偏りの検査は記録した手がかりと簡単な文字の特徴だけを見る。語の袋などの学習した分類器での近道の検査はしていない。

## 日本語の開発用評価を拡充する v3-small

既定は v2。次の手順で営業日・数値・規程・読解の38族228問を dev に追加する。

```sh
.venv-h2o/bin/python scripts/make_lora_synth.py generate --out data/lora-synth/v3-small --scale 0.004 --dev-only-pairs 3 --dev-set v3
.venv-h2o/bin/python scripts/make_lora_synth.py devcheck --data data/lora-synth/v3-small --base data/lora-synth/v2-small
```

日本語専門は計59族282問。旧54問は v2-small の dev の ID で抽出し、追加分と分けて報告する。
候補と基準を必ず同じ版で測り直す。追加問題は選抜専用で学習や類題作成には使わない。
