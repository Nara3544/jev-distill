#!/usr/bin/env python3
"""学習データ（SII-Decision の教師分布つき）と評価データ（JEVal）を共通形式の JSONL にする。

  python scripts/prepare_data.py            # ダウンロード（約0.1〜0.5GB）して変換
  python scripts/prepare_data.py --inspect  # 列名と1行目を見るだけ

ライセンスで絞る（licenses.json の tier）。既定は strict（Apache-2.0 で配る前提）:
  --license-policy strict      ok だけ（hold を除いたので約2.6万問より減る。件数は train_sources.json）
  --license-policy check       ok と check
  --license-policy sharealike  ok・check・sharealike（CC BY-SA を含む）
  --license-policy all         絞らない（hold も含む。手元で試すだけ。配らない）
hold（原典が未確認で保留: medqa, lex_glue の6種, headqa, cmb, jevforge）は all 以外では使わない。
実際に書き出した train の source と件数を data/train_sources.json に書く（NOTICE の元にする）。

出力（data/）:
  train.jsonl  学習用。train_target（教師の確率分布）があるものだけ
  val.jsonl    温度合わせと途中評価用
  jeval.jsonl  評価専用。学習データと本文が重なる問は train/val 側から除く
"""
import argparse
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from jevdistill.convert import jeval_row, sii_row  # noqa: E402
from jevdistill.overlap import OverlapIndex, check_targets  # noqa: E402
from jevdistill.grouping import drop_touching, overlaps, take_families  # noqa: E402
from jevdistill.schema import content_key, write_jsonl  # noqa: E402


POLICIES = {
    "strict": {"ok"},
    "check": {"ok", "check"},
    "sharealike": {"ok", "check", "sharealike"},
    "all": None,
}


def count_sources(rows):
    c = {}
    for r in rows:
        k = r.get("source")
        c[k] = c.get(k, 0) + 1
    return dict(sorted(c.items(), key=lambda kv: str(kv[0])))


def build_splits(tr, ev, lic, policy="strict", limit=0, seed=0, log=print, kl_holdout=0, shingle=True):
    """tr/ev は datasets の DatasetDict（または {split: [行, ...]} の dict）。

    返り値: train, val, jeval, manifest
    manifest の件数は、分割と --limit を済ませたあとの、実際に書き出す行から数える。
    """
    allowed_tiers = POLICIES[policy]

    def tier(source):
        return lic.get(source, {}).get("tier", "exclude")

    def allowed(source):
        return allowed_tiers is None or tier(source) in allowed_tiers

    # 評価データ
    ev_split = "test" if "test" in ev else list(ev.keys())[0]
    jeval, skipped = [], 0
    for i, row in enumerate(ev[ev_split]):
        r = jeval_row(dict(row), f"jeval-{i}")
        if r is None or r["gold"] is None:
            skipped += 1
            continue
        jeval.append(r)
    jeval_keys = {content_key(r): r["id"] for r in jeval}
    ovl = OverlapIndex(jeval, shingle=shingle)
    log(f"JEVal: {len(jeval)} 問（変換できず {skipped}）")

    dropped, stats, overlap_hits = {}, {}, []

    def convert(split, need="target"):
        """need="target": 教師分布が要る（train）。need="gold": 正解が要る（validation。教師分布は無い）。"""
        rows, leak, bad, nolic = [], 0, 0, 0
        how = {}
        drop = dropped.setdefault(split, {})
        for i, row in enumerate(tr[split]):
            src = row.get("source")
            if not allowed(src):
                nolic += 1
                drop[src] = drop.get(src, 0) + 1
                continue
            r = sii_row(dict(row), f"{split}-{i}")
            if r is None or r.get(need) is None:
                bad += 1
                continue
            ck = content_key(r)
            hit = "exact_state_question" if ck in jeval_keys else ovl.match(r)
            if hit == "exact_state_question":
                ovl.last_jeval_id = jeval_keys[ck]
            if hit:
                leak += 1  # 評価と同じ問・同じ本文は学習にも検証にも使わない
                how[hit] = how.get(hit, 0) + 1
                overlap_hits.append({"split": split, "id": r["id"], "source": src, "how": hit,
                                     "jeval_id": ovl.last_jeval_id, "state_head": r["state"][:160]})
                continue
            rows.append(r)
        stats[split] = {"kept": len(rows), "dropped_by_license": nolic, "dropped_jeval_overlap": leak,
                        "jeval_overlap_by_method": how, "dropped_unconvertible": bad}
        log(f"{split}: {len(rows)} 問（ライセンスで除外 {nolic}、JEVal と重複で除外 {leak} {how}、変換できず {bad}）")
        return rows

    train = convert("train")
    val = convert("validation", need="gold") if "validation" in tr else []
    val_from = "validation（公式。教師分布なし・正解あり）"
    # 問題族（同じ本文の正規化キー、または同じ group_id で鎖状につながる行の全体）で分ける。
    # 公式の評価（validation）を優先し、それと族でつながる行は train から外す。
    n0 = len(train)
    train, n_drop = drop_touching(train, val)
    if n_drop:
        log(f"train: 公式 val と同族のため {n_drop} 問を外した")
    stats["train_dropped_val_family"] = n_drop
    stats["val_dropped_train_overlap"] = 0
    val_kl = []
    if kl_holdout and train:
        # 教師分布への近さ（KL）を測るため、train から族ごと kl_holdout 問ほどを取り分ける（seed 固定）
        val_kl, train = take_families(train, kl_holdout, seed + 1)
        log(f"val_kl: train から {len(val_kl)} 問を族ごと取り分けた")
    if not val:
        # 公式の val が無いときの代わり: 族ごとに 2000 問ほど（1族が train 全体の半分を超えるなら取らない）
        n_val = min(2000, len(train) - max(1, len(train) // 10))  # 従来どおり 2000。ただし train を 1 割以上残す
        val, train = take_families(train, n_val, seed, max_family=max(1, (len(train) + len(val_kl)) // 2))
        val_from = f"train から族ごとに {n_val} 問ほど（seed 固定）"
    if not train:
        raise ValueError("族単位で分けると train が 0 問になる（同族の行が多すぎる）。--kl-holdout を減らすか教材を見直す")
    if not val:
        raise ValueError("族単位で分けられる val が 0 問（公式 val がなく、族が大きすぎる）")
    bad = overlaps({"train": train, "val": val, "val_kl": val_kl})
    if bad:
        raise RuntimeError(f"分割をまたぐ族が残った: {bad[:3]}")
    stats["family_split"] = {"train_rows_before": n0, "overlaps": 0}
    if limit:
        train, val, jeval = train[:limit], val[: max(200, limit // 10)], jeval[:limit]
        val_kl = val_kl[: max(200, limit // 10)]

    # 検査: 書き出す行に、許されない区分（hold・未知の出典など）が無いこと、教師分布が確率として正しいこと
    for name, rows in (("train", train), ("val", val), ("val_kl", val_kl)):
        bad_src = sorted({str(r.get("source")) for r in rows if not allowed(r.get("source"))})
        if bad_src:
            raise RuntimeError(f"{name} に許されない source: {bad_src}")
    tcheck = check_targets(train + val_kl)
    if tcheck["bad"]:
        raise RuntimeError(f"教師分布が不正な行がある: {tcheck}")

    train_counts = count_sources(train)
    held = sorted(k for k in train_counts if tier(k) == "hold")
    if held and policy != "all":
        raise RuntimeError(f"保留の source が混ざった: {held}")
    manifest = {
        "license_policy": policy,
        "allowed_tiers": sorted(allowed_tiers) if allowed_tiers is not None else "all",
        "rows": {"train": len(train), "val": len(val), "jeval": len(jeval)},
        "val_from": val_from,
        "limit": limit or None,
        # 実際に書き出した train.jsonl の source ごとの件数（NOTICE の元）
        "used": {str(k): {"rows": n, **lic.get(k, {})} for k, n in train_counts.items()},
        "val_sources": {str(k): n for k, n in count_sources(val).items()},
        "dropped_by_license": {sp: dict(sorted(d.items(), key=lambda kv: str(kv[0]))) for sp, d in dropped.items()},
        "convert_stats": stats,
        "target_check": tcheck,
        "val_kl_rows": len(val_kl),
        "val_kl_sources": {str(k): n for k, n in count_sources(val_kl).items()},
        "jeval_overlap_examples": overlap_hits[:200],
        "overlap_method": ovl.describe(),
    }
    if held:
        manifest["includes_hold_sources"] = held  # policy=all のときだけ。配らないこと
    manifest["_val_kl"] = val_kl
    return train, val, jeval, manifest


def write_outputs(out, train, val, jeval, manifest):
    os.makedirs(out, exist_ok=True)
    val_kl = manifest.pop("_val_kl", [])
    if val_kl:
        write_jsonl(os.path.join(out, "val_kl.jsonl"), val_kl)
    write_jsonl(os.path.join(out, "train.jsonl"), train)
    write_jsonl(os.path.join(out, "val.jsonl"), val)
    write_jsonl(os.path.join(out, "jeval.jsonl"), jeval)
    with open(os.path.join(out, "train_sources.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="試し用に件数を絞る")
    ap.add_argument("--license-policy", default="strict", choices=sorted(POLICIES))
    ap.add_argument("--licenses", default=os.path.join(ROOT, "licenses.json"))
    ap.add_argument("--out", default=None, help="書き出し先（省略時は config.json の data.out_dir）")
    ap.add_argument("--kl-holdout", type=int, default=1000, help="教師分布への近さを測るため train から取り分ける問数")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    from datasets import load_dataset

    tr = load_dataset(cfg["data"]["train_dataset"])
    ev = load_dataset(cfg["data"]["eval_dataset"])
    if args.inspect:
        for name, ds in (("train", tr), ("eval", ev)):
            for split, d in ds.items():
                print(f"[{name}/{split}] rows={len(d)} columns={d.column_names}")
                print(json.dumps(d[0], ensure_ascii=False, default=str)[:1500])
        return

    lic = json.load(open(args.licenses))["sources"]
    train, val, jeval, manifest = build_splits(tr, ev, lic, args.license_policy, args.limit,
                                              kl_holdout=args.kl_holdout)
    manifest["dataset"] = cfg["data"]["train_dataset"]
    manifest["eval_dataset"] = cfg["data"]["eval_dataset"]
    try:
        from huggingface_hub import HfApi  # 取得した版（リビジョン）を残す
        manifest["revisions"] = {d: HfApi().dataset_info(d).sha for d in
                                 (cfg["data"]["train_dataset"], cfg["data"]["eval_dataset"])}
    except Exception as e:  # noqa: BLE001
        manifest["revisions"] = f"取得できず: {type(e).__name__}"
    out = args.out or os.path.join(ROOT, cfg["data"]["out_dir"])
    write_outputs(out, train, val, jeval, manifest)
    print(f"書き出し完了: {out}（train {len(train)} / val {len(val)} / jeval {len(jeval)}）")


if __name__ == "__main__":
    main()
