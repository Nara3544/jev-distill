"""予測からの自動採点、train の誤答・過信の類題づくり、学習の経路への書き出し。mlx も torch も import しない。

予測ファイル（JSONL、1 行 1 問）は次のどれでもよい:
  {"id": ..., "p": [...]}                 … p は行の並び（文字の行は options の順、画像の行は q の順 = gold の順）
  {"row": {"id": ...}, "p": [...]}        … jevdistill.h2o_eval.run の戻りをそのまま書いたもの
  {"id": ..., "answer": "true" | key | "A"} … 確率のない答え（one-hot として採点。ECE は意味を持たない）
予測が無い問いは誤答として数える（fail closed）。missing に数を出す。

類題: train の行のうち、誤答か過信（誤答で最大の確率が --overconf 以上）のものについて、同じひな形・同じ族・同じ構造
  （対照の種類・問いの向きなど rule.structure）で、名前・数字・背景だけ新しい対照ペアを作る。
  eval / dev の行からは作らない（評価の答えに合わせて教材を増やすことになるため）。
  新しい行は既存の全分割と内容が重ならず、eval / dev の族の鍵とも重ならないことを確かめる。
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections import Counter, defaultdict

from . import synth_core as core
from .h2o_eval import _metrics, correct


# ---------------------------------------------------------------- 予測の読み込み
def load_predictions(path) -> dict:
    preds = {}
    for r in core.read_jsonl(path):
        rid = r.get("id") if "id" in r else (r.get("row") or {}).get("id")
        if rid is None:
            continue
        if r.get("p") is not None:
            preds[str(rid)] = {"p": [float(x) for x in r["p"]]}
        elif r.get("answer") is not None:
            preds[str(rid)] = {"answer": str(r["answer"])}
    return preds


def _p_for(row, pred):
    keys = core.option_keys_of(row)
    n = len(row["gold"])
    if pred is None:
        return None
    if "p" in pred:
        p = pred["p"]
        if len(p) != n:
            raise ValueError(f"{row['id']}: 予測の長さ {len(p)} が選択肢の数 {n} と違う")
        s = sum(p)
        return [x / s for x in p] if s > 0 else None
    a = pred["answer"].strip()
    labels = [chr(ord("A") + i) for i in range(n)]
    if a in keys:
        k = keys.index(a)
    elif a in labels:
        k = labels.index(a)
    elif a.lower() in ("true", "yes", "はい") and row["type"] == "noul":
        k = 0
    elif a.lower() in ("false", "no", "いいえ") and row["type"] == "noul":
        k = 1
    else:
        return None
    return [1.0 if i == k else 0.0 for i in range(n)]


# ---------------------------------------------------------------- 採点
def score(by_split, preds, overconf=0.8, splits=None):
    """戻り: (report, per_row)。report は分割 → 全体・分野・ひな形・評価タグごとの指標と、ペア正答率・過信の数。"""
    per_row = []
    for split, rows in by_split.items():
        if splits and split not in splits:
            continue
        for row in rows:
            p = _p_for(row, preds.get(row["id"]))
            if p is None:
                per_row.append({"id": row["id"], "split": split, "missing": True, "correct": False, "row": row})
                continue
            ok = correct(p, row["gold"])
            conf = max(p)
            per_row.append({"id": row["id"], "split": split, "missing": False, "correct": ok, "p": p, "conf": conf,
                            "p_gold": p[row["gold"].index(1.0)], "overconfident": (not ok) and conf >= overconf, "row": row})
    report = {}
    for split in sorted({r["split"] for r in per_row}):
        rs = [r for r in per_row if r["split"] == split]
        report[split] = _block(rs)
        for key in ("domain", "template"):
            groups = defaultdict(list)
            for r in rs:
                groups[r["row"][key]].append(r)
            report[split][f"by_{key}"] = {k: _block(v) for k, v in sorted(groups.items())}
        tags = defaultdict(list)
        for r in rs:
            for t in r["row"].get("eval_tags") or ():
                tags[t].append(r)
        report[split]["by_tag"] = {k: _block(v) for k, v in sorted(tags.items())}
    return report, per_row


def _block(rs):
    done = [r for r in rs if not r["missing"]]
    out = {"n": len(rs), "missing": len(rs) - len(done)}
    # 予測が無い問いは誤答として正答率に入れる
    out["acc"] = sum(r["correct"] for r in rs) / len(rs) if rs else None
    m = _metrics([r["p"] for r in done], [r["row"]["gold"] for r in done])
    out.update({k: v for k, v in m.items() if k in ("brier", "nll", "ece")})
    out["overconfident"] = sum(1 for r in done if r["overconfident"])
    pairs = defaultdict(list)
    for r in rs:
        pairs[r["row"]["pair_id"]].append(r["correct"])
    full = [v for v in pairs.values() if len(v) == 2]
    out["pairs"] = len(full)
    out["pair_acc"] = sum(all(v) for v in full) / len(full) if full else None
    return out


def mistakes(per_row, split="train"):
    """類題の元にする行（誤答・過信・予測なし）。"""
    out = []
    for r in per_row:
        if r["split"] != split:
            continue
        if r["missing"] or not r["correct"] or r.get("overconfident"):
            reason = "missing" if r["missing"] else ("overconfident" if r.get("overconfident") else "wrong")
            out.append({"id": r["id"], "pair_id": r["row"]["pair_id"], "template": r["row"]["template"],
                        "family": r["row"]["family"], "reason": reason, "conf": r.get("conf"), "p_gold": r.get("p_gold")})
    return out


# ---------------------------------------------------------------- 類題
def _fam_tuple(t, fid):
    pre = t.name + ":"
    if not fid.startswith(pre):
        raise ValueError(f"族の鍵 {fid} がひな形 {t.name} のものでない")
    fam = tuple(fid[len(pre):].split("|"))
    if fam not in t.families:
        raise ValueError(f"族 {fid} が今のひな形にない（生成コードが変わった？）")
    return fam


POSITION_RULE = "remedial-joint-minimize-v2"


class _PositionPlanner:
    """類題の choice の正解位置を決める。PairBuilder.pos_counter の代わりに置く。

    PairBuilder.build() は `pos_counter[n] % n` を row -0 の正解位置 w にし、row -1 の正解は残りの選択肢を乱数で
    並べた中の位置 q（0..n-2）から決まる（q < w なら q、そうでなければ q + 1）。q と、名前・数字・背景を決める
    乱数の流れは w に左右されない。そこで、まず w = 0 で試しに作って q を知り（probe）、同じ乱数の状態から
    選んだ w で作り直す（make_remedial）。こうすると 2 行の正解位置の組 (w, row -1 の位置) を両方とも数えて選べる。

    以前の make_remedial は元の行ごとに PairBuilder を作り直し、数も進めなかったので、row -0 の正解が
    いつも先頭だった。improvement_cycle.make_remedial_balanced は数を進めるが、位置が 0,1,2,… と周期的に回る
    （組の番号 mod n・直前の組の位置で当たる）。

    選び方: いくつかの集計（選択肢の数・ひな形・ペア内の行・類題の番号 j・同じ元の行）で、選んだときの偏り
    （各集計のその位置の数の重みつきの和）を計算し、最小から SLACK 以内の位置から seed で決まる別の乱数で
    1 つ選ぶ（決定的な最小化だけだと「直前と同じ位置は来ない」という順番の手がかりが残るため）。"""

    # (集計の範囲, 重み)。各範囲で row -0 と row -1 の位置をそれぞれ数える（"all" は 2 行をまとめて数える）
    MARGINALS = (("n", 1.0), ("template", 2.0), ("j", 1.0), ("source", 1.0))
    SLACK = 6.0

    def __init__(self, seed, round_):
        self.seed, self.round_ = seed, round_
        self.counts = defaultdict(Counter)
        self.cur = None
        self.chosen = {}
        self.probing = False

    def begin(self, template, source_pair, j, pair_id):
        self.cur = {"template": template, "source": source_pair, "j": j, "pair_id": pair_id}
        self.chosen = {}

    def _keys(self, n):
        c = self.cur
        sub = {"n": (), "template": (c["template"],), "j": (c["j"],), "source": (c["template"], c["source"])}
        return [((scope, n) + sub[scope], wt) for scope, wt in self.MARGINALS]

    def __getitem__(self, n):
        if self.probing:
            return 0
        if n not in self.chosen:
            raise RuntimeError(f"{self.cur['pair_id']}: {n} 択の正解位置を決める前に作ろうとした")
        return self.chosen[n]

    @staticmethod
    def row1_pos(q, w):
        return q if q < w else q + 1

    def decide(self, probe_rows):
        """w = 0 で作った行から row -1 の q を読み、w を決める。戻り: w"""
        n = len(probe_rows[0]["gold"])
        if probe_rows[0]["gold"].index(1.0) != 0:
            raise RuntimeError(f"{probe_rows[0]['id']}: 試しに作った行の正解が先頭でない（PairBuilder の並べ方が変わった？）")
        q = probe_rows[1]["gold"].index(1.0) - 1
        keys = self._keys(n)
        cost = []
        for w in range(n):
            p1 = self.row1_pos(q, w)
            c = 0.0
            for k, wt in keys:
                c += wt * (self.counts[k + ("row0",)][w] + self.counts[k + ("row1",)][p1]
                           + self.counts[k + ("all",)][w] + self.counts[k + ("all",)][p1])
            cost.append(c)
        lo = min(cost)
        cand = [w for w in range(n) if cost[w] <= lo + self.SLACK + 1e-9]
        rng = core.rng_for(self.seed, "remedial-position", self.round_, self.cur["pair_id"], n)
        self.chosen[n] = cand[rng.randrange(len(cand))]
        return self.chosen[n]

    def commit(self, rows):
        if rows[0]["type"] != "choice":
            return
        n = len(rows[0]["gold"])
        got = [r["gold"].index(1.0) for r in rows]
        if got[0] != self.chosen.get(n):
            raise RuntimeError(f"{rows[0]['id']}: 正解位置 {got[0]} が決めた位置 {self.chosen.get(n)} と違う")
        for k, _wt in self._keys(n):
            self.counts[k + ("row0",)][got[0]] += 1
            self.counts[k + ("row1",)][got[1]] += 1
            self.counts[k + ("all",)][got[0]] += 1
            self.counts[k + ("all",)][got[1]] += 1


def _same_but_order(a_rows, b_rows):
    """選択肢の並びのほかは同じ行か（試しに作った行と作り直した行の照合）。"""
    for a, b in zip(a_rows, b_rows):
        ka, kb = core.option_keys_of(a), core.option_keys_of(b)
        if (a["rule"] != b["rule"] or a.get("state") != b.get("state") or sorted(ka) != sorted(kb)
                or ka[a["gold"].index(1.0)] != kb[b["gold"].index(1.0)] or a.get("eval_tags") != b.get("eval_tags")):
            return False
    return len(a_rows) == len(b_rows)


def _build_planned(pb, planner, rng, fam, pid, force):
    """planner で正解位置を決めて 1 組作る。戻りは PairBuilder.build と同じ。"""
    state = rng.getstate()
    planner.probing = True
    try:
        res = pb.build(rng, fam, pid, 0, force=force, fonts=core.FONTS_TRAIN)
    finally:
        planner.probing = False
    if res is None or res[0][0]["type"] != "choice":
        if res is not None:
            planner.chosen = {}
        return res
    after = rng.getstate()
    planner.decide(res[0])
    rng.setstate(state)
    res2 = pb.build(rng, fam, pid, 0, force=force, fonts=core.FONTS_TRAIN)
    if res2 is None or rng.getstate() != after or not _same_but_order(res[0], res2[0]):
        raise RuntimeError(f"{pid}: 正解位置だけを変えて作り直せなかった（PairBuilder の乱数の使い方が変わった？）")
    return res2


def answer_position_report(rows) -> dict:
    """choice の行の正解位置を、選択肢の数・ひな形・ペア内の行（id の末尾）・類題の番号 j（pair_id の末尾）ごとに数える。
    max_dev は一様（1/n）からの最大のずれ。"""
    groups = defaultdict(Counter)
    for r in rows:
        if r.get("type") != "choice":
            continue
        n, g = len(r["gold"]), r["gold"].index(1.0)
        groups[("by_n", str(n))][g] += 1
        groups[("by_template", f"{r['template']}/{n}")][g] += 1
        groups[("by_row_in_pair", f"{n}/row-{r['id'].rsplit('-', 1)[1]}")][g] += 1
        if r.get("remedial_of"):
            groups[("by_item", f"{n}/j={r['pair_id'].rsplit('-', 1)[1]}")][g] += 1
    out = {}
    for (kind, name), c in sorted(groups.items()):
        n = int(name.split("/")[0]) if kind != "by_template" else int(name.rsplit("/", 1)[1])
        tot = sum(c.values())
        out.setdefault(kind, {})[name] = {"n": tot, "counts": [c.get(i, 0) for i in range(n)],
                                          "max_dev": round(max(abs(c.get(i, 0) / tot - 1 / n) for i in range(n)), 4)}
    return out


def make_remedial(dataset_root, mist, out_root, seed, *, per_item=2, round_=1, max_new=0, replace=False):
    """mist: mistakes() の戻り（または同じ形）。戻り: (rows, manifest)。out_root にフォルダごと作る。
    choice の正解位置は _PositionPlanner で決める（先頭に固定しない・周期にしない・seed で再現する）。"""
    by_split = core.load_dataset(dataset_root)
    rows_by_id = {r["id"]: r for v in by_split.values() for r in v}
    bad = [m["id"] for m in mist if rows_by_id.get(m["id"], {}).get("split") != "train"]
    if bad:
        raise ValueError(f"train 以外の行（または不明な id）から類題は作らない: {bad[:5]}")
    core.load_templates(sorted({rows_by_id[m["id"]]["domain"] for m in mist}) or core.DOMAINS)
    used = {k for v in by_split.values() for r in v for k in r.get("content_keys", [])}
    blocked = {k for s in ("eval", "dev") for r in by_split.get(s, []) for k in r.get("family_keys", [])}
    # 以前の類題（同じデータセットの remedial-* と out_root の隣）とも重ねない
    for name in sorted(os.listdir(dataset_root)):
        p = os.path.join(dataset_root, name, "train.jsonl")
        if name.startswith("remedial") and os.path.exists(p):
            used |= {k for r in core.read_jsonl(p) for k in r.get("content_keys", [])}
    out_root = os.path.abspath(out_root)
    if core._nonempty(out_root) and not replace:
        raise FileExistsError(f"{out_root} には既に中身がある（別の --out か --replace）")
    parent = os.path.dirname(out_root)
    os.makedirs(parent, exist_ok=True)
    stage = tempfile.mkdtemp(prefix=f".{os.path.basename(out_root)}.staging-", dir=parent)
    try:
        new_rows = []
        srcs = []
        seen_pairs = set()
        for m in mist:
            src = rows_by_id[m["id"]]
            if src["pair_id"] in seen_pairs:
                continue
            seen_pairs.add(src["pair_id"])
            srcs.append((src, m.get("reason")))
        planner = _PositionPlanner(seed, round_)
        builders, exhausted = {}, 0
        for src, reason in srcs:
            t = core.TEMPLATES[src["template"]]
            fam = _fam_tuple(t, src["family"])
            pb = builders.get(t.name)
            if pb is None:
                pb = builders[t.name] = core.PairBuilder(t, "train", seed, stage, out_root)
                pb.pos_counter = planner
            force = dict(src["rule"].get("structure") or {})
            for j in range(per_item):
                if max_new and len(new_rows) >= max_new * 2:
                    break
                pid = f"{src['pair_id']}-r{round_}-{j}"
                planner.begin(t.name, src["pair_id"], j, pid)
                rng = core.rng_for(seed, "remedial", round_, src["pair_id"], j)
                got = None
                for _ in range(core.MAX_ATTEMPTS):
                    res = _build_planned(pb, planner, rng, fam, pid, force)
                    if res is None:
                        continue
                    rs, keys, canv = res
                    ck = set().union(*(k[0] for k in keys))
                    fk = set().union(*(k[1] for k in keys))
                    if ck & used or fk & blocked:
                        continue
                    got = (rs, ck, canv)
                    break
                if got is None:
                    exhausted += 1
                    continue  # 族が尽きた（数を manifest に残す）
                rs, ck, canv = got
                planner.commit(rs)
                pb.save(rs, canv)
                used |= ck
                for r in rs:
                    r["remedial_of"] = src["id"]
                    r["remedial_reason"] = reason
                    r["remedial_round"] = round_
                new_rows += rs
        new_rows.sort(key=lambda r: r["id"])
        core.write_jsonl(os.path.join(stage, "train.jsonl"), new_rows)
        rep = core.check_rows({"train": new_rows, **{s: by_split[s] for s in ("eval", "dev") if s in by_split}},
                              image_root=stage, published_root=out_root)
        if rep["errors"]:
            raise RuntimeError(f"類題の検査に失敗: {rep['errors'][:5]}")
        man = {"version": core.VERSION, "kind": "remedial", "round": round_, "seed": seed, "per_item": per_item,
               "sources": len(srcs), "rows": len(new_rows), "pairs": len(new_rows) // 2, "exhausted": exhausted,
               "position_rule": POSITION_RULE, "answer_position": answer_position_report(new_rows),
               "by_reason": _count(m.get("reason") for m in mist), "by_template": _count(r["template"] for r in new_rows),
               "jsonl_sha256": core.file_sha256(os.path.join(stage, "train.jsonl")), "code_sha256": core.code_sha(),
               "dataset": os.path.abspath(dataset_root), "checks": {"errors": len(rep["errors"]), "warnings": len(rep["warnings"])}}
        with open(os.path.join(stage, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(man, f, ensure_ascii=False, indent=1)
        if os.path.isdir(out_root):
            if core._nonempty(out_root):
                os.rename(out_root, f"{out_root}.old-{time.strftime('%Y%m%d-%H%M%S')}")
            else:
                os.rmdir(out_root)
        os.rename(stage, out_root)
        return new_rows, man
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _count(xs):
    out = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- 学習の経路への書き出し
LICENSE_ENTRY = {"tier": "ok", "license": "自作（jevdistill/synth_*.py の生成物。外部データ・教師モデルの出力を含まない）",
                 "upstream": "jev-distill の生成コード", "checked": "生成コード"}


def _copy_lines(src, f):
    n = 0
    with open(src, encoding="utf-8") as g:
        for line in g:
            if line.strip():
                f.write(line if line.endswith("\n") else line + "\n")
                n += 1
    return n


def export(dataset_root, out_root, *, extra_train=(), text_target="rule_soft", base_text=None, base_screens=None,
           base_screens_dev=None, base_dev_ja=None, licenses=None):
    """train_h2o_student.py にそのまま渡せる形に書き出す（既存のファイルは読むだけ）。

    text_target: 文字の train 行の target（教師の確率の欄）に何を入れるか。
      "rule_soft" … rule_soft を入れる（target_kind="rule_soft"。教師モデルではなくラベル平滑化）
      "onehot"    … gold をそのまま入れる（target_kind="gold_onehot"）
      "none"      … 入れない（その行は学習側で teacher に入らず、replay（元の H2O の確率）にしか使われない）
    """
    if text_target not in ("rule_soft", "onehot", "none"):
        raise ValueError(text_target)
    by_split = core.load_dataset(dataset_root)
    train = list(by_split.get("train", []))
    for p in extra_train:
        train += core.read_jsonl(p)
    out_root = os.path.abspath(out_root)
    if core._nonempty(out_root):
        raise FileExistsError(f"{out_root} には既に中身がある")
    os.makedirs(out_root, exist_ok=True)
    is_img = lambda r: bool(r.get("images"))  # noqa: E731

    def text_row(r):
        r = dict(r)
        if text_target == "rule_soft":
            r["target"], r["target_kind"] = list(r["rule_soft"]), "rule_soft"
        elif text_target == "onehot":
            r["target"], r["target_kind"] = list(r["gold"]), "gold_onehot"
        return r

    counts = {}

    def write(name, base, rows, fn=lambda r: r):
        path = os.path.join(out_root, name)
        with open(path, "w", encoding="utf-8") as f:
            nb = _copy_lines(base, f) if base else 0
            for r in rows:
                f.write(json.dumps(fn(r), ensure_ascii=False) + "\n")
        counts[name] = {"base": nb, "synth": len(rows), "base_file": base}

    write("screens_train.jsonl", base_screens, [r for r in train if is_img(r)])
    write("screens_dev.jsonl", base_screens_dev, [r for r in by_split.get("dev", []) if is_img(r)])
    write("screens_eval.jsonl", None, [r for r in by_split.get("eval", []) if is_img(r)])
    write("text_train.jsonl", base_text, [r for r in train if not is_img(r)], text_row)
    write("dev_ja.jsonl", base_dev_ja, [r for r in by_split.get("dev", []) if not is_img(r)])
    write("text_eval.jsonl", None, [r for r in by_split.get("eval", []) if not is_img(r)])
    lic_src = licenses or os.path.join(core.ROOT, "licenses.json")
    lic = json.load(open(lic_src, encoding="utf-8"))
    lic.setdefault("sources", {})[core.SOURCE] = LICENSE_ENTRY
    with open(os.path.join(out_root, "licenses.json"), "w", encoding="utf-8") as f:
        json.dump(lic, f, ensure_ascii=False, indent=1)
    man = {"version": core.VERSION, "kind": "export", "dataset": os.path.abspath(dataset_root), "text_target": text_target,
           "extra_train": [os.path.abspath(p) for p in extra_train], "files": counts, "licenses_from": lic_src,
           "sha256": {n: core.file_sha256(os.path.join(out_root, n)) for n in sorted(counts)}}
    with open(os.path.join(out_root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return man


def training_compat(export_root, seed=0, dev_text_n=200, replay_n=1500, holdout=()):
    """書き出したファイルを、train_h2o_student.py と同じ分け方（grouping.split_training・許諾・teacher の保留）に
    通し、生成した行がどの用途に入るかを数える（mlx を使わない）。"""
    from .grouping import split_training
    from .h2o_select import filter_teacher

    rd = lambda n: core.read_jsonl(os.path.join(export_root, n))  # noqa: E731
    lic = json.load(open(os.path.join(export_root, "licenses.json"), encoding="utf-8"))["sources"]
    rows = [r for r in rd("text_train.jsonl") if (lic.get(r.get("source")) or {}).get("tier") == "ok"]
    screens, dev_s, hold_s = rd("screens_train.jsonl"), rd("screens_dev.jsonl"), rd("screens_eval.jsonl")
    sp = split_training(rows, screens, dev_text_n=dev_text_n, replay_n=replay_n, dev_image_pairs=0, seed=seed,
                        holdout=list(holdout) + rd("dev_ja.jsonl") + rd("text_eval.jsonl"),
                        image_key=lambda r: tuple(core.file_sha256(core.resolve(p)) for p in r["images"]),
                        dev_screens=dev_s, holdout_screens=hold_s)
    teacher, _held, stats = filter_teacher(sp["teacher"])
    syn = lambda rs: sum(1 for r in rs if r.get("source") == core.SOURCE or r.get("label_source") == "rule")  # noqa: E731
    return {"teacher": syn(teacher), "teacher_held": stats["held_by_source"].get(core.SOURCE, 0), "replay": syn(sp["replay"]),
            "dev_text": syn(sp["dev_text"]), "image": syn(sp["image"]), "dev_image": syn(sp["dev_image"]),
            "dropped_image_dup": sp["dropped_image_dup"], "dropped_dev_image_dup": sp["dropped_dev_image_dup"],
            "dropped_holdout": sp["dropped_holdout"], "all": {k: len(v) for k, v in sp.items() if isinstance(v, list)}}


def prompt_compat(rows, model_dir=None):
    """本番の shim（読むだけ）で、各行の問いの文字列とラベルが作れるかを確かめる。トークナイザも重みも読まない。"""
    from .h2o_prompt import DEFAULT_MODEL, H2OPrompt, row_to_question

    pr = H2OPrompt(model_dir or DEFAULT_MODEL)
    bad, n = [], 0
    for r in rows:
        try:
            if "q" in r:
                q = r["q"]
            else:
                q, _perm = row_to_question(r)
            if r.get("images"):
                _t, names, labels = pr.image_prompt(r.get("state", ""), q, len(r["images"]))
            else:
                _t, names, labels = pr.text_prompt(r.get("state", ""), q)
            if len(labels) != len(r["gold"]):
                bad.append((r["id"], f"ラベル {len(labels)} と gold {len(r['gold'])}"))
            n += 1
        except Exception as e:  # noqa: BLE001
            bad.append((r["id"], repr(e)[:200]))
    return {"n": n, "bad": bad}


# ---------------------------------------------------------------- 近道の基準（モデルではない）
def baseline_predictions(by_split, kind="first", conf=0.9):
    """決定則の予測。採点・類題づくりの配線の確認と、近道の強さの参考に使う。
    first … いつも先頭の選択肢 / true … noul は true、choice は先頭 / uniform … 一様"""
    out = []
    for rows in by_split.values():
        for r in rows:
            n = len(r["gold"])
            if kind == "uniform":
                p = [1.0 / n] * n
            else:
                p = [(1.0 - conf) / (n - 1)] * n
                p[0] = conf
            out.append({"id": r["id"], "p": p})
    return out


# ---------------------------------------------------------------- 予測を作る（モデルを読む側は scripts/predict_lora_synth.py）
def predict_rows(student, rows, max_tokens=None):
    """h2o_eval.run（本番と同じ読み出し）で予測し、予測ファイルの行（id, p, n_tokens）にする。"""
    from .h2o_eval import run

    out = []
    for rec in run(student, rows, max_tokens=max_tokens):
        if "p" in rec:
            out.append({"id": rec["row"]["id"], "p": rec["p"], "n_tokens": rec["n_tokens"]})
        else:
            out.append({"id": rec["row"]["id"], "skipped": rec.get("skipped"), "n_tokens": rec.get("n_tokens")})
    return out
