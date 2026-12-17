# ライセンスの確認（2026-12-17）

目標: 作ったモデルを **Apache-2.0** で配る。法律の専門家の確認ではなく、公開情報を読んだまとめ。

## 結論
- **生徒**: mmBERT-base（MIT）は Apache-2.0 で配るモデルに使える。MIT の著作権表示を NOTICE に残す。
  比較用の SII-Decision-4B（Apache-2.0、元は Qwen3.5-4B で Apache-2.0）も使える。
- **教師**: 学習データの `train_target` は、元の Qwen3.8-27B（Apache-2.0）に2回考えさせて平均した確率。
  **Jev や Gemini Decision の出力ではない**（SII-27B のモデルカードに明記）。教師の面では問題ない。
- **学習データ（SII-Decision-27B-Training-Data）**: データセット全体のライセンスはなく、元データごとの規約に従う。
  そこで元データ37種を1つずつ調べ、`licenses.json` に4段階で分けた。

| 区分 | 中身 | 問数（学習用 39,279 のうち） |
|---|---|---:|
| ok | Apache-2.0 / MIT / CC0 / CC BY（帰属表示が要る） | 25,701（65.4%）から hold の分を引いた数（未計測。教材を落としたあと `train_sources.json` で確定） |
| hold | 表示は ok だが原典が未確認（medqa, lex_glue の6種, headqa, cmb, jevforge）。2026-12-17 に strict から外した | 未計測 |
| check | 出どころが確定しない（typed-decisions） | 349（0.9%） |
| sharealike | CC BY-SA を含む（arc_challenge, boolq, vitaminc, mnli, paws） | 4,174（10.6%） |
| exclude | 非営利・研究限定・表示なし・出どころ不明 | 9,055（23.1%） |

除くもの: chaosnli（CC BY-NC）、reclor（非営利の研究限定）、logiqa（表示なし）、logiqa2（CC BY-NC-SA）、
scienceqa（CC BY-NC-SA）、conditionalqa（表示なし）、kev（Yelp・Amazon レビューを含む寄せ集め）、decider（出どころ不明）。

- **JEVal**: 一括ライセンスがなく、元データの整理も「まだ」と書かれている。**評価にだけ使い、学習・同梱・再配布はしない。**
  `prepare_data.py` はもともと JEVal と同じ問を学習から除いている。

## Apache-2.0 で配るときの方針（既定）
1. `python scripts/prepare_data.py`（既定 `--license-policy strict`）で **ok だけ**で学習する（hold は除く。件数は train_sources.json）。
2. 書き出される `data/train_sources.json`（使った元データと件数）をもとに、配るモデルに NOTICE を付ける:
   mmBERT の MIT 表示、SII-Decision-27B（Apache-2.0）と Qwen3.8-27B の表示、CC BY の元データ一覧と出典。
3. モデルカードに「学習データは上の元データ。JEVal は評価のみ」と書く。

広げたいとき:
- `--license-policy check` : typed-decisions の出どころ（LocalLLaMA/typed-decisions〈Apache-2.0〉か、同名の CC BY-SA 版か）を確かめてから。
- `--license-policy sharealike` : CC BY-SA のデータで学習した重みに SA が及ぶかは解釈が割れている。Apache-2.0 にこだわるなら入れない。
- `--license-policy all` : 手元で精度を比べるだけ。このモデルは配らない。

## まだ確かめていないこと
- medqa は HF の複製版の表示（CC BY 4.0）で判断した。原典（jind11/MedQA）の表示は見ていない。
- lex_glue の各サブセット、headqa、cmb などは HF カードの表示を信じた。原典の規約までは読んでいない。
- 除いた分（主に推論・読解系の reclor / logiqa / scienceqa）で精度がどれだけ落ちるかは未計測。
  strict と all で学習して JEVal で並べれば分かる（学習は2回になる）。
