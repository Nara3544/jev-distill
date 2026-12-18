# improvement-cycle: 専門 LoRA の自動改善サイクル

lora-synth（`LORA_SYNTH.md`）の教材・採点・書き出しを使い、専門 LoRA（image / operation / ja）を 1 巡ずつ改善する手順を、
CPU だけで回せる段階に分けたもの。予測と学習は GPU を使うので、このサイクルは**回すコマンドを出すだけ**。
学習は、ユーザーがその巡の計画を了承した後で `train --execute` を付けたときにだけ実行する。
本番には自動で反映しない。改善した候補は、ルーター向けの候補 JSON として作業フォルダに書くだけ。

| ファイル | 役割 |
|---|---|
| `jevdistill/improvement_cycle.py` | 本体（段階・照合・監査記録・比較・候補 JSON）。mlx / torch を import しない |
| `jevdistill/pred_provenance.py` | 予測の出どころの記録（`<予測>.prov.json`）の作成と照合 |
| `scripts/predict_lora_synth.py` | 予測（GPU）。予測と出どころの記録を書く。サイクルはコマンドを出すだけ |
| `scripts/improvement_cycle.py` | CLI（init / status / verify / analyze / remedial / plan / approve / train / register / evaluate / redo / clear-halt） |
| `tests/test_improvement_cycle.py` | CPU の模擬一巡テスト（決定則の予測・偽の学習・ルーターの受け取り。一時フォルダにだけ書く） |

## expert と分野（init の `--domains` で上書きできる）

| expert | 分野（lora-synth の domain） |
|---|---|
| image | screen, state_change |
| operation | action, safety |
| ja | ja_business, deadline |

## 1 巡の段階

段階の順番は固定。前の段階が済んでいないと次へ進めない。

1. **analyze**（CPU）: 基準のモデル（incumbent）で作った **train の予測だけ**を採点し、誤答と過信（誤答で最大の確率が 0.8 以上）を抽出する。
   - dev / eval の id が 1 件でも入った予測は止める（halt）。expert の train 以外の id は受け付けない。
   - 予測が 1 件でも欠けたら止める（`max_missing` で許容量を変えられる）。
   - 類題の元にする行の選び方: 過信を先、次に正解の確率が低い順。ひな形ごとに 30 行まで、1 巡で 200 行まで。
   - 出力: `round-NNN/analyze/weakness.json`（分野・ひな形・タグ別の正答率・過信、弱いひな形の順位）、`mistakes.jsonl`、予測の写し。
   - 弱点が 0 件なら、その巡は `no_weakness` で終わる。
2. **remedial**（CPU）: 弱点の train 行から類題を作る（`make_remedial_balanced`）。
   規則は `synth_score.make_remedial` と同じ（同じひな形・族・構造で、名前・数字・背景が新しい対照ペア）。
   違いは、choice の正解位置をひな形ごとに順に回すこと（`make_remedial` は偏りが最小になる位置を選ぶ）と、乱数の名前空間。
   - 品質監査: ルールから正解を計算し直す・族の分離・対照ペア・偏り（`core.check_rows`）、split=train、`label_source=rule`、
     生成時の `target` が null、expert の分野であること、元の行がこの巡の弱点の一覧にあること、画像があること、choice の正解位置の偏り。
   - 漏洩検査: 次と、id・族の鍵・内容の鍵・本文の骨格・画像の sha256 が 1 つも重ならないこと。
     - 生成した dev / eval
     - 既存の評価セット（`existing=light`: screens-v3 eval/dev・ui32・dev-ja・ja15。`heavy` は v2 val / val_kl / jeval も）
     - 元の train と前の巡の類題（内容の重なり）
   - 教師の検査: `source` / `label_source` / `target_kind` / `teacher` などに jev / gemini を含む行があれば止める。
   - 監査で 1 件でも誤りがあれば止める。出力: `remedial/rows/`（train.jsonl・画像・manifest）、`remedial/audit.json`。
3. **plan**（CPU）: 学習用に書き出し（`synth_score.export`）、再現できる学習計画を作る。
   - 書き出すのは expert の train ＋ 今までの巡の類題（＋ `with_base` のとき v2 train・screens-v3 train）。**dev / eval は書き出さない**
     （書き出しの dev / eval のファイルが空であることを確かめる）。書き出した全行にもう一度漏洩検査と教師の検査をかける。
   - best 選びの dev は既存の `data/screens-v3/dev.jsonl` と `data/dev-ja/dev_ja.jsonl`。生成した dev はサイクルの比較だけに使う。
   - 生成した dev / eval の全部は、学習から外す一覧として `--holdout` / `--screens-holdout` にだけ渡す（教材ではない）。
   - `plan.json`: argv、cwd、env、入力ファイルとコード（train_h2o_student.py など）の sha256、seed、合成コードの sha256、
     データセットの sha256、期待する adapter の場所。`plan_sha256` が計画の指紋。`plan.sh` は同じコマンドを手で回す用。
   - `--compat` を付けると、学習側の分け方（`grouping.split_training`・許諾・teacher の保留）に通して用途ごとの行数を数える。
4. **approve**（ユーザー）: `--plan-sha <plan_sha256>` と `--run-name <run 名>` が計画と一致したときだけ通る。
   端末では run 名をもう一度打ち込んで確かめる。了承する前に、入力とコードの sha256 を照合し直す。
   1 回の了承で学習は 1 回だけ。計画を作り直すと指紋が変わるので、了承も取り直しになる。
5. **train**: 了承済みの計画を実行する。
   - `--execute` が無ければコマンドを表示するだけ。
   - 入力が了承のときと 1 バイトでも違えば止める。`train_h2o_student.py` が動いているあいだ（本番学習を含む）は始めない。
     run のフォルダが既にあっても始めない。`runs_root` を既定から変えていたら実際の学習はしない（試験用の設定とみなす）。
   - 終了コードが 0 でなければ止める。同じ了承では学習し直さない（`redo --stage approve` で了承を取り直す）。
   - 終わると **register** する。`plan.sh` を手で回した場合も register で登録する。
   - register の照合: 計画どおりの場所にあるか、了承より後に作られたか、`adapter_config.json` の run_config（name・model・train・screens・
     licenses・dev・holdout・sources・seed）と base_model_dir が計画と一致するか、ルーターの検査（`expert_router.check_adapter`:
     LoRA の設定・safetensors の見出し・基盤の版）を通るか。そのうえで `adapters.safetensors` と `adapter_config.json` の
     sha256 を記録する。
6. **evaluate**（CPU）: 候補（と基準）で作った **expert の dev の予測**を受け取り、基準と比べる。
   - 予測は出どころの記録と照合してから使う（下の「予測の出どころの照合」）。登録した adapter が変わっていたら止める。
   - 比べるもの: 正答率、ペア正答率、確率（NLL・Brier・ECE・正解の確率の平均）、分野・ひな形・タグごとの正答率、
     正解→誤答に反転した行、両方正解から崩れたペア、独立な族ごとの正答数の差。
   - 判定は 3 つ。しきい値は init の `--set` で変えられる。

     **rejected**（1 つでも当たれば不合格）

     | 条件 | 既定 |
     |---|---|
     | 正答率が上がっていない | 差が 0 以下 |
     | ペア正答率の低下 | `pair_tol` 0（下がらない） |
     | NLL / Brier / ECE の悪化 | 0.02 / 0.01 / 0.03 まで |
     | 区分ごとの正答率の低下（n ≥ 8） | 0.05 まで |
     | 正解→誤答の行 | 5% まで |
     | 崩れたペア | 5% まで |

     **held**（退行は無く正答率も上がったが、改善の根拠が足りない。1 つでも届かなければ保留）

     | 条件 | 既定 |
     |---|---|
     | 正答率の向上 | `min_acc_gain` 0.02 以上 |
     | dev の独立な族の数 | `min_dev_families` 20 以上 |
     | 改善した族 − 悪化した族 | `min_gain_families` 5 以上 |
     | 族ごとの検定の p 値 | `family_alpha` 0.05 未満 |
     | 改善した族のひな形の種類 | `min_gain_templates` 2 以上 |
     | 行単位の McNemar | 既定は報告だけ。`mcnemar_alpha` を入れると p < alpha も要る |

     **candidate**: どちらにも当たらない。
   - 族ごとの検定: 対照ペア・同じ族・族の鍵を 1 つでも共有する行を、1 つの独立な単位にまとめる。単位ごとに正答数の差
     （候補 − 基準）を出し、符号を入れ替えた全通りの中で今回以上の改善になる割合を p とする（片側の正確検定）。
     同じ族の問いが 30 問よくなっても、独立な証拠は 1 つと数える。悪化が無ければ、5 つの族の改善で p = 1/32 になる。
   - candidate のときだけ `round-NNN/evaluate/candidate.json` を書く（形は下の「候補 JSON」）。書く直前に adapter の sha256 と
     ルーターの検査をもう一度確かめる。held は理由と根拠を `hold.json` に書く。held と rejected では基準を変えない。
   - 候補は、次の巡の基準（incumbent）になる。基準の dev 予測は記録して、次の巡でも照合し直して使い回す。

### 予測の出どころの照合

`predict_lora_synth.py` は、予測と一緒に `<予測>.prov.json` を書く。analyze・evaluate・`init --baseline-dev-pred` は、予測を次と照合する。
ファイルの更新時刻は見ない。

| 対象 | 照合するもの |
|---|---|
| 基盤 | フォルダの全ファイルの sha256（`__pycache__`・`.cache` を除く）が init のときと同じ |
| adapter | `adapters.safetensors` と `adapter_config.json` の sha256・場所。基準が元の 8bit なら adapter なし |
| 推論の条件 | 読み出し方・`max_tokens`（設定の既定 4096）・serve_config・推論コードの sha256 が決めたとおり。基準と候補では、ライブラリの版・ラベル・画素も同じ |
| 入力 | 行ごとの内容の sha256、行の過不足、画像の sha256（予測の直前と直後に確認）、モデルに渡したトークン列（基準と候補で同じ） |
| 予測 | ファイルの sha256・行数・id の重複。確率は有限・非負・合計 1 で、数が選択肢と同じ |
| 模擬 | 本物の H2OStudent 以外で作った予測は `simulated: true`。本物のサイクルでは使えない |

- 記録が無い・欄が足りない・取り違え・行の不足は、断る（終了コード 2。状態は変わらないので、正しい予測を渡し直せる）。
- 記録と中身の食い違い（書き換え）と、eval の予測の混入は、止める（3）。train の予測では dev の混入と、飛ばした行も止める。
- 推論コードを変えると、前に作った予測は使えない。基準の dev 予測も作り直して `--base-pred` で渡す。

### 模擬のサイクル

`runs_root` か `base_model` が既定と違う、または `simulation=true` のサイクルは模擬になる。模擬では candidate.json を書かず、
`simulated_candidate.json`（`{"simulated": true, "candidate": {…}}`）を書く。この形のままではルーターは受け取らない。

### 候補 JSON（ルーター向け）

キーはこの 5 つだけ。余分なキーは付けない。

```json
{"schema_version": 1, "expert": "image|operation|ja", "adapter_dir": "絶対パス", "adapter_sha256": "adapters.safetensors の sha256", "status": "candidate"}
```

書く前に、サイクル側とルーター側（`jevdistill/expert_router.py`）の `validate_candidate` を両方通す。登録簿への submit・有効化はしない。
テストでは、偽の基盤と小さな LoRA で書いた候補を一時フォルダの登録簿に渡し、受け取り・人の承認・照合まで通ることを確かめた。

## 手順

```sh
W=data/improvement_cycle/ja-c1      # 作業フォルダ（新規。中身があると init は断る）
CLI=".venv-h2o/bin/python scripts/improvement_cycle.py"
$CLI init --work $W --dataset data/lora-synth/v2-small --expert ja [--baseline-adapter <基準の LoRA>] \
    [--set existing=heavy] [--train-arg=--steps --train-arg=300]
$CLI status --work $W                  # 次の段階と、予測（GPU）のコマンド
# ↓ GPU。本番学習が止まっているときにユーザーが回す（status が出すコマンド）
.venv-h2o/bin/python scripts/predict_lora_synth.py --data $W/views/train --splits train \
    --model <基盤の絶対パス> --max-tokens 4096 --out $W/pred-train-r001-base.jsonl
$CLI analyze  --work $W --pred $W/pred-train-r001-base.jsonl
$CLI remedial --work $W
$CLI plan     --work $W --compat       # plan.json を読む
$CLI approve  --work $W --plan-sha <plan_sha256> --run-name ic-ja-c1-ja-r1
$CLI train    --work $W --execute      # 本番学習が止まっているときだけ。--execute なしは表示だけ
# ↓ GPU。候補と基準の dev 予測（status が出すコマンド）
$CLI evaluate --work $W --cand-pred <候補の dev 予測> --base-pred <基準の dev 予測>
$CLI status   --work $W                # candidate.json / hold.json の場所。次の巡は analyze から
```

- `views/train/train.jsonl` と `views/dev/dev.jsonl` は、init のときに作る expert の分野だけの写し。予測はこれに対して作る。
  2 巡目からは、前の巡の類題も `--extra` で train の予測に入れる（status が出すコマンドに入っている）。
- 終了コード: 0 は成功。2 は使い方・前提の誤りで、状態は変えない（断った記録だけ残す）。3 は異常による停止で、halted に記録する。
- CLI は既定で `nice 10` で動く。

## 再開・異常時停止・監査記録

- `state.json`: 設定、元のデータセットの 5 ファイル（train / dev / eval / manifest / eval_lock）の sha256、views の sha256、
  巡ごとの各段階の出力の sha256、基準（incumbent）、halted。書き込みは一時ファイルから置き換える（atomic）。
- 開くたびに次を照合する。1 つでも違えば halted にして止める。
  - 監査記録の連鎖
  - 元のデータセットと views
  - 済んだ段階の全出力
  - 基準の adapter
- 途中で落ちた段階のフォルダは `<段階>.incomplete-<時刻>` に退避して、その段階からやり直せる。
  落ちたプロセスが残したロックは、pid が無いことを確かめてから外し、その旨を記録する。動いているプロセスがロックを持っていれば断る。
- 異常で止まったら、`status` で原因を見て直してから `clear-halt --note "…"` で解除する。解除する前にも照合し、通らなければ解除しない。
- `redo --stage <段階> --note "…"`: 進行中の巡で、その段階から後を `*.redo-<時刻>` に退避してやり直す。analyze と、終わった巡はやり直さない。
- `audit.jsonl`: 1 行 1 件。seq・時刻・出来事・巡・段階・詳細・直前の hash と自分の hash を持つ連鎖になっている。
  記録する出来事: init、round_start、各段階の完了、train_start / train_exit、断った操作（refused）、halt / clear_halt、redo、
  incomplete_moved、stale_lock_removed、round_end。書き換えも切り詰めも `verify` で見つかる（state.json の件数・末尾の hash とも照合する）。

## 制約（このサイクルがしないこと）

- ネットワーク・ダウンロード・インストール・外部 API・課金・サーバーを使わない。mlx / torch を import しない。
- 予測と学習は自分では回さない。予測のコマンドは出すだけ。学習は了承の後に `--execute` を付けたときだけ実行する。
- 本番学習に干渉しない。`train_h2o_student.py` が動いていれば学習を始めない。CPU の段階は nice で動く。
- 本番に自動で反映しない。書くのは作業フォルダの中だけで、ルーターの登録簿・models/・runs/ には書かない
  （runs/ に書くのは了承済みの学習そのものだけ）。
- 最終評価（eval）は判断に使わない。予測を受け付けない。dev は比較にだけ使い、教材にも best 選びにも使わない。
- 教師は生成ルールだけ。Jev / Gemini Decision の出力は使わない。Hydrogen（`hydrogen/`）は使わない。外部の有志コードは使わない。
- 既存のファイル（synth_* / make_lora_synth / train_h2o_student / data/ / licenses.json など）は読むだけで、変えていない。

## 今回の実測（2026-12-18、CPU だけ、nice 15）

- `tests/test_improvement_cycle.py`: 39 件すべて通過（約 11 秒）。`tests/test_lora_synth.py` と `tests/test_expert_router.py` も通過。
- 変異試験: 照合と判定の条件を 18 か所、1 つずつ外した写しでテストを回し、18 か所すべてで失敗した（外す前は 39 件通過）。
- 模擬一巡: CLI で `data/lora-synth/v1-small` を読むだけで使った（`existing=heavy`・`with_base`・`--compat`。作業フォルダは一時領域）。
  予測は決定則（基準は先頭を 0.9、候補は正解を 0.85）、学習は偽の adapter。**モデルの性能の測定ではない。**

  | expert | train | 類題（監査の誤り） | dev（行 / 独立な族） | 改善した族 | 判定 | 時間 |
  |---|---|---|---|---|---|---|
  | ja | 120 | 240 行（0） | 54 / 21 | 21 | simulated_candidate | 13 秒 |
  | image | 60 | 120 行（0） | 42 / 11 | 11 | held（族が 20 未満） | 22 秒 |
  | operation | 60 | 118 行（0） | 36 / 11 | 11 | held（族が 20 未満） | 20 秒 |

  - 了承の前と後の `train --execute`（試験用の runs_root）と、元の 8bit の予測を候補として渡した evaluate は、どれも断った（2）。
- dev を広げた `data/lora-synth/v2-small` でも、同じ模擬一巡を既定のしきい値のまま回した（予測は決定則、学習は偽の adapter。性能の測定ではない）。

  | expert | データ | dev（行 / 独立な族） | 漏洩 | 学習に入った dev の行 | 判定 |
  |---|---|---|---|---|---|
  | image | v2-small | 144 / 28 | 0 | 0 | simulated_candidate |
  | operation | v2-small | 138 / 28 | 0 | 0 | simulated_candidate |
  | ja | v2-small（dev は v1-small と同じ） | 54 / 21 | 0 | 0 | simulated_candidate |
  | image（対照） | v1-small | 42 / 11 | 0 | 0 | held（族が 20 未満） |

## 見つけたこと・未検証・既知の限界

- **image と operation の dev の族不足は解消した（2026-12-18）。** v1-small では独立な族が 11 で、`min_dev_families` 20 に届かず必ず保留になった。
  dev 専用の族を 17 ずつ足した `data/lora-synth/v2-small` では、どちらも 28 族になる。判定のしきい値は変えていない。
  image と operation のサイクルは v2-small で init する。族の一覧と検査は `LORA_SYNTH.md` の「dev だけを広げた版」。
- v2-small の dev は、行の約 7 割（image 102/144、operation 102/138）が train に無い問い方になる。学習した問い方だけが良くなった候補は、
  全体の正答率の伸びが薄まり、`min_acc_gain` 0.02 に届かず保留になることがある。v1-small と v2-small の dev の点数は比べない。
- ja の dev も族は 21 しかない。小さな改善は、本物でも保留になりやすい。
- 同じ dev を最大 5 巡まで使う。検定の p は巡の数で補正していないので、巡を重ねるほど偶然通る見込みが上がる。
- 出どころの記録は署名ではない。取り違え・欠け・書き換え・模擬の混入は見つけるが、記録ごと辻褄を合わせて作り直した偽造は防げない。
- 基盤の指紋は init で 1 回、予測で 2 回、約 4.8 GB を読む。
- **choice の正解位置**: `synth_score.make_remedial` は 2026-12-18 に直り、1 問目の正解が先頭に固定されなくなった
  （ペアの 2 行の位置をまとめて数え、偏りが最小に近い位置から seed で選ぶ）。サイクルの `make_remedial_balanced` は位置を
  順に回すので先頭には固定されないが、0, 1, 2, … の周期が残る。監査では偏り（4 択で 16 行以上かつずれ 0.2 超）を誤りにするが、
  周期は見ていない。
- 実際の GPU での予測・学習・`train --execute` は回していない。`subprocess_runner` は、偽の runner と同じ呼び方で動く前提。
  register が読む `best/adapter_config.json` の run_config の欄名は、train_h2o_student.py の今の保存の形（`save_adapters` の extra）に合わせている。
- 了承した人が誰かは確かめない。CLI で plan_sha256 と run 名を打ち込んだことだけを記録する。
- 教師の検査は、欄の文字列に jev / gemini を含むかを見るだけ。既存の v2 train の教師確率の出どころまでは確かめない（既存の許諾と絞り込みに従う）。
- `plan/holdout/` には、生成した dev / eval の本文の写しがある（学習から外すための一覧）。教材として渡さないことは、plan の監査と argv の位置で守っている。
- `with_base` のとき、書き出しは v2 train（約 21 MB）の写しを含むので、1 巡で約 25 MB になる。
