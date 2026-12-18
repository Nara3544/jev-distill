# improvement-cycle: 専門 LoRA の自動改善サイクル

lora-synth（`LORA_SYNTH.md`）の教材・採点・書き出しを使い、専門 LoRA（image / operation / ja）を 1 巡ずつ改善する手順を、
CPU だけで回せる段階に分けたもの。予測と学習は GPU を使うので、このサイクルは**回すコマンドを出すだけ**。
学習は、ユーザーがその巡の計画を了承した後で `train --execute` を付けたときにだけ実行する。
本番には自動で反映しない。改善した候補は、ルーター向けの候補 JSON として作業フォルダに書くだけ。

| ファイル | 役割 |
|---|---|
| `jevdistill/improvement_cycle.py` | 本体（段階・照合・監査記録・比較・候補 JSON）。mlx / torch を import しない |
| `scripts/improvement_cycle.py` | CLI（init / status / verify / analyze / remedial / plan / approve / train / register / evaluate / redo / clear-halt） |
| `tests/test_improvement_cycle.py` | CPU の模擬一巡テスト（決定則の予測と偽の学習。一時フォルダにだけ書く） |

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
   違いは 2 つ。ひな形ごとに PairBuilder を 1 つにして choice の正解位置を組ごとに回すことと、前の巡の類題とも内容が重ならないこと。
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
     licenses・dev・holdout・sources・seed）と base_model_dir が計画と一致するか。そのうえで `adapters.safetensors` の sha256 を記録する。
6. **evaluate**（CPU）: 候補（と基準）で作った **expert の dev の予測**を受け取り、基準と比べる。
   - eval の id が入っていたら止める。dev 以外の id や予測の欠けがあっても止める。
   - adapter が登録のときと違う場合と、候補の予測が adapter より古い場合も止める。
   - 比べるもの: 正答率、ペア正答率、確率（NLL・Brier・ECE・正解の確率の平均）、分野・ひな形・タグごとの正答率、
     正解→誤答に反転した行、両方正解から崩れたペア、McNemar の正確検定の p 値。
   - 合格条件（既定。init の `--set` で変えられる）:

     | 条件 | 既定 |
     |---|---|
     | 正答率の向上 | 0 より大きく、`min_acc_gain` 0.01 以上 |
     | ペア正答率の低下 | `pair_tol` 0（下がらない） |
     | NLL / Brier / ECE の悪化 | 0.02 / 0.01 / 0.03 まで |
     | 区分ごとの正答率の低下（n ≥ 8） | 0.05 まで |
     | 正解→誤答の行 | 5% まで |
     | 崩れたペア | 5% まで |
     | McNemar | 既定は報告だけ。`mcnemar_alpha` を入れると p < alpha も条件にする |
   - すべて通ったときだけ `round-NNN/evaluate/candidate.json` を書く（形は下の「候補 JSON」）。書く直前に adapter の sha256 をもう一度確かめる。
     通らなければ候補は書かず、その巡は `rejected` で終わる。
   - 合格した候補は、次の巡の基準（incumbent）になる。基準の dev 予測は記録して、次の巡でも使い回す（sha256 で照合する）。

### 候補 JSON（ルーター向け）

キーはこの 5 つだけ。余分なキーは付けない。

```json
{"schema_version": 1, "expert": "image|operation|ja", "adapter_dir": "絶対パス", "adapter_sha256": "adapters.safetensors の sha256", "status": "candidate"}
```

サイクル側の `validate_candidate` で形を確かめる。並行して作られている `jevdistill/expert_router.py` の `validate_candidate`
（読むだけ）でも通ることを、テストと模擬一巡で確かめた。登録簿への submit・有効化はしない。

## 手順

```sh
W=data/improvement_cycle/ja-c1      # 作業フォルダ（新規。中身があると init は断る）
CLI=".venv-h2o/bin/python scripts/improvement_cycle.py"
$CLI init --work $W --dataset data/lora-synth/v1-small --expert ja [--baseline-adapter <基準の LoRA>] \
    [--set existing=heavy] [--train-arg=--steps --train-arg=300]
$CLI status --work $W                  # 次の段階と、予測（GPU）のコマンド
# ↓ GPU。本番学習が止まっているときにユーザーが回す（status が出すコマンド）
.venv-h2o/bin/python scripts/predict_lora_synth.py --data $W/views/train --splits train --out $W/pred-train-r001-base.jsonl
$CLI analyze  --work $W --pred $W/pred-train-r001-base.jsonl
$CLI remedial --work $W
$CLI plan     --work $W --compat       # plan.json を読む
$CLI approve  --work $W --plan-sha <plan_sha256> --run-name ic-ja-c1-ja-r1
$CLI train    --work $W --execute      # 本番学習が止まっているときだけ。--execute なしは表示だけ
# ↓ GPU。候補と基準の dev 予測（status が出すコマンド）
$CLI evaluate --work $W --cand-pred <候補の dev 予測> --base-pred <基準の dev 予測>
$CLI status   --work $W                # candidate.json の場所。次の巡は analyze から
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
- 本番に自動で反映しない。書くのは作業フォルダの candidate.json だけで、ルーターの登録簿・models/・runs/ には書かない
  （runs/ に書くのは了承済みの学習そのものだけ）。
- 最終評価（eval）は判断に使わない。予測を受け付けない。dev は比較にだけ使い、教材にも best 選びにも使わない。
- 教師は生成ルールだけ。Jev / Gemini Decision の出力は使わない。Hydrogen（`hydrogen/`）は使わない。外部の有志コードは使わない。
- 既存のファイル（synth_* / make_lora_synth / train_h2o_student / data/ / licenses.json など）は読むだけで、変えていない。

## 今回の実測（2026-12-18、CPU だけ。本番学習 v3-s4 が動いている横で nice 15）

- `tests/test_improvement_cycle.py`: 20 件すべて通過（7.3 秒）。内容:
  - 一巡の通し（ja、`existing=light`）と、2 巡目が弱点なしで閉じること
  - 不合格では候補を書かないこと、1 つのひな形の退行で不合格になること
  - dev / eval の予測の混入・予測の欠けで止まること、本番学習の検出、了承が 1 回だけ使えること、了承の後に入力を変えると止まること
  - 計画と違う adapter を拒むこと、出力・監査記録の改ざんの検出、落ちた後の再開と残ったロックの片付け、同時に使えないこと
  - 漏洩・教師の検査、正解位置を回すこと、断った操作の記録、CLI、image の一巡（Pillow とヒラギノがあるとき）
  - 既存の `tests/test_lora_synth.py`（21 件）も通過
- 模擬一巡: CLI で `data/lora-synth/v1-small` を読むだけで使い、作業フォルダは一時領域に置いた。
  - 予測は決定則（train と基準の dev は先頭を 0.9、候補の dev は正解を 0.85）で、学習は偽の adapter で置き換えた。
  - 設定は `with_base` あり・`existing=heavy`・`--compat`。

  | expert | train（正答率 / 誤答・過信） | 類題 | 監査（誤り・警告・重なり） | 書き出し（text / screens） | dev（行 / 組） | 判定 | 時間 |
  |---|---|---|---|---|---|---|---|
  | ja | 120（0.458 / 65・65） | 240 行 | 0・0・0 | 20,354 / 840 | 54 / 27 | 候補 | 15 秒 |
  | image | 60（0.450 / 33・33） | 120 行 | 0・0・0 | 19,994 / 1,020 | 42 / 21 | 候補 | 24 秒 |
  | operation | 60（0.417 / 35・35） | 118 行 | 0・0・0 | 20,054 / 958 | 36 / 18 | 候補 | 26 秒 |

  - 学習側の分け方: ja の生成行は teacher 324・replay 30・train 内の dev_text 6（train の行が学習側の dev に回ったもので、生成した dev ではない）。
    image の生成行は image 180、operation は teacher 60・image 118。保留 0、holdout との重なりで外れた行 0。
  - 了承の前の `train --execute` は断った（終了コード 2）。了承の後の `--execute` は、試験用の runs_root なので断った（2）。どちらも監査記録に残った。
  - 候補 JSON 3 つは、サイクル側とルーター側の `validate_candidate` を通った。

## 見つけたこと・未検証・既知の限界

- **既存の `synth_score.make_remedial` の偏り（変えていない）**: 元の行ごとに PairBuilder を作り直し、正解位置の数を進めない。
  そのため類題の 1 問目の正解が、choice ではいつも先頭になる。実データで 4 択の類題 50 行のうち 25 行が先頭だった。
  サイクルは位置を回す `make_remedial_balanced` を使い、監査で正解位置の偏り（4 択で 16 行以上かつずれ 0.2 超）を誤りにする。
  `make_lora_synth.py remedial` を直接使う場合は、この偏りが残る。
- 予測ファイルにはモデルの識別子が無いので、どのモデルの予測かまでは確かめられない。確かめられるのは、候補の予測が adapter より新しいことだけ。
  analyze の `--model-label` は自己申告。
- dev が小さい（36〜54 行）。`min_acc_gain` 0.01 は 1 行（1/54 ≈ 0.019）より小さいので、1 行の改善でも条件を満たす。
  本番で使う前に dev を大きくするか、`mcnemar_alpha` を設定することを勧める。
- 実際の GPU での予測・学習・`train --execute` は回していない。`subprocess_runner` は、偽の runner と同じ呼び方で動く前提。
  register が読む `best/adapter_config.json` の run_config の欄名は、train_h2o_student.py の今の保存の形（`save_adapters` の extra）に合わせている。
- 了承した人が誰かは確かめない。CLI で plan_sha256 と run 名を打ち込んだことだけを記録する。
- 教師の検査は、欄の文字列に jev / gemini を含むかを見るだけ。既存の v2 train の教師確率の出どころまでは確かめない（既存の許諾と絞り込みに従う）。
- `plan/holdout/` には、生成した dev / eval の本文の写しがある（学習から外すための一覧）。教材として渡さないことは、plan の監査と argv の位置で守っている。
- `with_base` のとき、書き出しは v2 train（約 21 MB）の写しを含むので、1 巡で約 25 MB になる。
