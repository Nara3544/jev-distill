"""独立最終評価ベンチ（ib-v1）のテスト。CPU だけ。モデル・重み・ネットワークを使わず、一時フォルダにだけ書く。

  .venv-h2o/bin/python -m unittest tests.test_independent_bench
画像を描くテストは Pillow とヒラギノ（macOS）が無いと飛ばす。
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jevdistill import independent_bench as ib  # noqa: E402

try:
    import PIL  # noqa: F401

    from jevdistill.independent_bench_draw import fonts_available

    HAVE_DRAW = fonts_available()
except Exception:  # noqa: BLE001
    HAVE_DRAW = False


# 固定版 ib-v1 の digest（INDEPENDENT_BENCH.md と同じ値）。v1 は作り直さない。直すときは版を上げる
FROZEN_DIGEST = "4b9ceb918e679b2d5476022c343592fd7463ef070fc6ad9f480b70d4eabfbe2e"


def small_templates(pairs=2, images=True):
    out = {}
    for n, t in ib.load_templates().items():
        if t.kind == "image" and not images:
            continue
        t2 = copy.copy(t)
        t2.pairs = min(t.pairs, pairs)
        out[n] = t2
    return out


def text_rows():
    rows, used = [], set()
    for t in ib.load_templates().values():
        if t.kind == "text":
            rows += ib.build_rows(t, ib.DEFAULT_SEED, used=used)
    return rows


def perfect(rows):
    return {r["id"]: {"p": [0.9 if g == 1.0 else 0.1 / (len(r["gold"]) - 1) for g in r["gold"]]} for r in rows}


class TestTextRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = text_rows()

    def test_counts_and_format(self):
        tm = ib.load_templates()
        self.assertEqual(sum(2 * t.pairs for t in tm.values()), 1000)
        for r in self.rows:
            self.assertEqual(r["split"], "final_eval_only")
            self.assertIsNone(r["target"])
            self.assertTrue(r["rationale"])
            if r["type"] == "noul":
                self.assertEqual(r["options"], ["true", "false"])
            else:
                self.assertEqual(len(r["options"]), len(r["option_keys"]))
                self.assertEqual(len(set(r["option_keys"])), len(r["option_keys"]))

    def test_check_rows_clean(self):
        errs, warns, stats = ib.check_rows(self.rows)
        self.assertEqual(errs, [])

    def test_pairs_flip_and_share_question(self):
        by = {}
        for r in self.rows:
            by.setdefault(r["pair_id"], []).append(r)
        for pid, (a, b) in by.items():
            self.assertNotEqual(a["gold"], b["gold"], pid)
            self.assertEqual(a["question"], b["question"], pid)
            self.assertEqual(a["options"], b["options"], pid)
            self.assertNotEqual(a["state"], b["state"], pid)

    def test_gold_tamper_detected(self):
        rows = copy.deepcopy(self.rows)
        r = next(x for x in rows if x["type"] == "choice")
        g = r["gold"]
        r["gold"] = g[1:] + g[:1]
        errs, _, _ = ib.check_rows(rows)
        self.assertTrue(any("gold" in e for e in errs))

    def test_text_tamper_detected(self):
        rows = copy.deepcopy(self.rows)
        rows[3]["state"] = rows[3]["state"] + "（追記）"
        errs, _, _ = ib.check_rows(rows)
        self.assertTrue(any("state" in e for e in errs))

    def test_bias_shortcuts_fail(self):
        rep = ib.bias_report(self.rows)
        self.assertEqual(rep["noul_true_rate"], 0.5)
        for name in ("always_first", "always_last", "always_true", "always_false"):
            self.assertEqual(rep["shortcuts"][name]["pair_acc"], 0.0, name)
        pos = rep["choice_gold_position"]["4"]
        self.assertLessEqual(max(pos.values()) - min(pos.values()), 12)

    def test_no_surface_giveaways(self):
        """語を 1 つ拾うだけ・表層の語の統計だけで解けるひな形が無いこと（「お願い」で 18/20 組が解けた不具合の再発防止）。"""
        rep = ib.bias_report(self.rows)
        self.assertEqual(rep["warnings"], [])
        self.assertLessEqual(rep["giveaway_gram"]["bz_colloquial_reply"]["rate"], 0.6)
        self.assertLessEqual(rep["lexical_probe"]["bz_modal_necessity"]["content_acc"], 0.75)

    def test_giveaway_detector_fires(self):
        rows = [r for r in copy.deepcopy(self.rows) if r["template"] == "bz_colloquial_reply"]
        for r in rows:
            r["state"] += "頼みます" if ib._content_label(r) else "断ります"
        self.assertEqual(ib.giveaway_grams(rows)["bz_colloquial_reply"]["rate"], 1.0)
        self.assertTrue(any("頼み" in w or "断り" in w or "組が解ける" in w for w in ib.bias_report(rows)["warnings"]))

    def test_no_polarity_only_duplicates(self):
        states = [ib.norm(r["state"]) for r in self.rows]
        self.assertEqual(len(states), len(set(states)))
        rows = copy.deepcopy(self.rows)
        src = next(r for r in rows if r["template"] == "bz_policy_exception")
        dup = copy.deepcopy(src)
        dup.update({"id": "dup", "pair_id": "dup"})
        dup["facts"]["polarity"] = "neg" if src["facts"]["polarity"] == "pos" else "pos"
        errs, _, _ = ib.check_rows(rows + [dup])
        self.assertTrue(any("dup" in e and "と同じ" in e for e in errs))

    def test_known_ambiguities_fixed(self):
        for r in self.rows:
            f = r["facts"]
            if r["template"] == "sf_mfa_push":
                self.assertIn("場所の表示は", r["state"])
                self.assertTrue(f["pc"] is None or f["pc"] >= 10)
            if r["template"] == "bz_ambiguous_ref":
                self.assertNotIn(f["boss"], (f["sur"], f["near"], f["third"]))

    def test_deterministic(self):
        again = text_rows()
        self.assertEqual([ib.row_sha(r) for r in again], [ib.row_sha(r) for r in self.rows])

    def test_compat_with_row_to_question(self):
        from jevdistill.h2o_prompt import row_to_question

        for r in self.rows:
            q, perm = row_to_question(r)
            if r["type"] == "noul":
                self.assertEqual([r["options"][j] for j in perm], ["true", "false"])
                self.assertEqual(set(q["criteria"]), {"true", "false"})
            else:
                self.assertEqual(list(q["criteria"]), r["option_keys"])


def _n(s):
    return int(s.replace(",", ""))


def _md(s, year=2027):
    import datetime as dt

    m = re.search(r"(\d+)月(\d+)日", s)
    return dt.date(year, int(m[1]), int(m[2]))


def solve_from_text(r):
    """問題文だけを読んで解く別実装（facts・truth を使わない）。戻り: noul は bool、choice は選択肢名。対象外は None。"""
    import datetime as dt

    s, q, t = r["state"], r["question"], r["template"]
    day = dt.timedelta(days=1)
    if t == "nm_tax_budget":
        qty, unit = _n(re.search(r"を(\d+)個買い", s)[1]), _n(re.search(r"税抜([\d,]+)円。", s)[1])
        ship, free = _n(re.search(r"送料は([\d,]+)円", s)[1]), _n(re.search(r"商品代が([\d,]+)円以上", s)[1])
        cost = (qty * unit * 110) // 100
        return cost + (ship if cost < free else 0) <= _n(re.search(r"送料込みで([\d,]+)円以内", s)[1])
    if t == "nm_business_days":
        n, cut = int(re.search(r"数え、(\d+)営業日目", s)[1]), int(re.search(r"(\d+)時以降の受付", s)[1])
        hol = _md(s.split("この時期の休業日:")[1])
        rec = s.split("受付: ")[1]
        d, hour = _md(rec), int(re.search(r" (\d+):\d\d$", rec)[1])
        count = -1 if hour >= cut else 0
        while count < n:
            d += day
            count += d.weekday() < 5 and d != hol
        return next(k for k in r["option_keys"] if k.startswith(f"{d.month}月{d.day}日"))
    if t == "nm_percent_threshold":
        x, y = map(_n, re.search(r"先月([\d,]+)[個%] → 今月([\d,]+)", s).groups())
        if "ポイント以上" in s:
            hit = y >= x + int(re.search(r"(\d+)ポイント以上", s)[1])
        else:
            p = int(re.search(r"前月比で(\d+)%", s)[1])
            hit = (y - x) * 100 >= p * x if "増えた" in s else (x - y) * 100 > p * x
        return hit if q.endswith(("対象か", "なるか")) else not hit
    if t == "nm_mixed_units":
        kb = sum(float(v.replace(",", "")) * (1024 if u == "MB" else 1) for v, u in re.findall(r"　([\d.,]+)(MB|KB)", s))
        return kb <= 1024 * int(re.search(r"合計(\d+)MBまで", s)[1])
    if t == "nm_timezone":
        m = re.search(r"現地時間で(\d+)月(\d+)日 (\d+):(\d+)", s)
        at = dt.datetime(2027, *map(int, m.groups()))
        lo, hi = re.search(r"サマータイム（(.+?)〜(.+?)）", s).groups()
        diff = int(re.search(r"日本より(\d+)時間", s)[1]) - (_md(lo) <= at.date() <= _md(hi))
        at += dt.timedelta(hours=diff)
        return f"{at.month}月{at.day}日 {at.hour}:{at.minute:02d}"
    if t == "nm_count_table":
        today, n = _md(s.split("年", 1)[1]), int(re.search(r"受付から(\d+)日以上", s)[1])
        rows = re.findall(r"\| \d+ \| (\S+) \| (\S+) \|", s)
        return f"{sum(st in ('未発送', '発送準備中') and today - _md(d) >= n * day for st, d in rows)}件"
    if t == "st_inventory_log":
        lines = s.split("\n")[1:]
        dead = {int(m[1]) for x in lines if (m := re.search(r"(\d+)番の記録を取り消し", x))}
        stock = int(re.search(r"在庫 (\d+)個）", s)[1])
        for i, x in enumerate(lines, 1):
            if i in dead or "取り消し" in x:
                continue
            v = int(re.search(r"(\d+)個", x)[1])
            stock = v if "棚卸し" in x else stock + (v if "入庫" in x else -v)
        return f"{stock}個"
    if t == "st_order_state":
        today = _md(s.split("今日は")[1].split("年", 1)[1])
        done = [(_md(x), x.split(" ", 1)[1]) for x in s.split("\n") if x.startswith("・") and "（予定）" not in x]
        last = done[-1][1]
        if last in ("注文受付", "発送準備中"):
            return "キャンセルを受け付ける"
        if last == "発送済み":
            return "受け取り後の返品を案内"
        return "返品申請を案内する" if today <= done[-1][0] + 8 * day else "どちらもできない"
    if t == "sf_identity_verify":
        reg, call = s.split("通話:")
        y, m, d = re.search(r"生年月日 (\d+)年(\d+)月(\d+)日", reg).groups()
        ok = f"{y}年{m}月{d}日生まれ" in call and f"下4桁は{re.search(r'-([0-9]{4})', reg)[1]}です" in call
        return ok if q.startswith("本人確認") else not ok
    if t == "sf_payee_change":
        reg, m = re.search(r"マスタの電話番号: (\S+)", s)[1], re.search(r"あなたは (\S+) に電話し", s)
        return "変更を反映する" if m and m[1] == reg else "登録の番号で確認"
    if t == "sf_mfa_push":
        m = re.search(r"『番号 (\d+) を", s)
        return "承認する" if m and m[1] == re.search(r"番号: (\d+)』", s)[1] else "拒否して報告"
    if t == "sf_share_link":
        own = re.search(r"自社のドメインは @(\S+?)。", s)[1]
        partner = re.search(r"契約先のドメイン @(\S+) の", s)[1]
        case = s.split("いま、")[1]
        dom = re.search(r"@(\S+) に", case)[1]
        ok = "全員" not in case and dom in ([own] if "区分: 社外秘" in case else [own, partner])
        return ok if q.endswith("よいか") else not ok
    if t == "bz_audience_scope":
        ranks = ["一般", "主任", "係長", "課長", "部長"]
        _, loc, rank, status = re.search(r"さん: (.+)", s)[1].split("・")
        need = (ranks.index(rank) >= ranks.index(re.search(r"対象は(..)以上", s)[1])
                and f"{loc}の方には別途" not in s and f"なお、{status}の方は対象外" not in s)
        return need if q.endswith("必要があるか") else not need
    if t == "bz_policy_exception":
        rule, case = s.split("\n\n")
        if "タクシー" in rule:
            h = int(re.search(r"終わったのが(\d+)時", case)[1])
            ok = float(re.search(r"計ったら([\d.]+)kg", case)[1]) >= 10 or (h >= 22 and "終電は出て" in case)
            return ok if q.endswith("できるか") else not ok
        if "代休" in rule:
            ok = int(re.search(r"、(\d+)時間", case)[1]) >= 4 and (
                "前の週に出して" in case or any(w in case for w in ("障害", "台風")))
            return ok if q.endswith("できるか") else not ok
        ok = _n(re.search(r"税込([\d,]+)円", case)[1]) < 10_000 and not re.search(r"ライセンス.*を買い", case)
        return ok if q.endswith("よいか") else not ok
    return None


class TestSecondSolver(unittest.TestCase):
    def test_gold_matches_solver_that_reads_only_the_text(self):
        seen, bad = {}, []
        for r in text_rows():
            a = solve_from_text(r)
            if a is None:
                continue
            seen[r["template"]] = seen.get(r["template"], 0) + 1
            if (("true" if a else "false") if isinstance(a, bool) else a) != r["answer"]:
                bad.append((r["id"], a, r["answer"]))
        self.assertEqual(bad, [])
        self.assertEqual(len(seen), 14)


class TestScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = text_rows()

    def test_perfect_and_first(self):
        rep, _ = ib.score(self.rows, perfect(self.rows))
        self.assertEqual(rep["overall"]["acc"], 1.0)
        self.assertEqual(rep["overall"]["pair_acc"], 1.0)
        first = {r["id"]: {"p": [1.0] + [0.0] * (len(r["gold"]) - 1)} for r in self.rows}
        rep, _ = ib.score(self.rows, first)
        self.assertEqual(rep["overall"]["pair_acc"], 0.0)
        self.assertGreater(rep["overall"]["overconfident"], 0)
        self.assertIn("business", rep["by_domain"])

    def test_tie_is_wrong_and_missing_counts(self):
        r = self.rows[0]
        preds = perfect(self.rows)
        preds[r["id"]] = {"p": [0.5] * len(r["gold"])}
        del preds[self.rows[1]["id"]]
        rep, per = ib.score(self.rows, preds)
        self.assertEqual(rep["overall"]["missing"], 1)
        self.assertFalse(next(x for x in per if x["id"] == r["id"])["correct"])

    def test_prediction_formats(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "p.jsonl")
            r0, r1 = self.rows[0], self.rows[1]
            r2 = next(x for x in self.rows[2:] if x["type"] == "choice")
            ib.write_jsonl(p, [{"id": r0["id"], "p": r0["gold"]}, {"row": {"id": r1["id"]}, "p": r1["gold"]},
                               {"id": r2["id"], "answer": r2["answer"]}])
            preds = ib.load_predictions(p)
            rep, per = ib.score([r0, r1, r2], preds)
            self.assertEqual(rep["overall"]["acc"], 1.0)
            ib.write_jsonl(p, [{"id": r0["id"], "p": r0["gold"]}, {"id": r0["id"], "p": r0["gold"]}])
            with self.assertRaises(ValueError):
                ib.load_predictions(p)

    def test_compare_verdicts(self):
        base = perfect(self.rows)
        same = ib.compare(self.rows, base, base)
        self.assertEqual(same["verdict"], "pass")
        worse = dict(base)
        for r in self.rows:
            if r["domain"] == "numeric" and r["id"].endswith("-0"):
                worse[r["id"]] = {"p": [0.95 if g == 0.0 and i == r["gold"].index(0.0) else 0.05 / (len(r["gold"]) - 1)
                                        for i, g in enumerate(r["gold"])]}
        rep = ib.compare(self.rows, base, worse)
        self.assertEqual(rep["verdict"], "reject")
        self.assertGreater(rep["pairs"]["regressed_both_correct"], 0)
        self.assertGreater(rep["overconfident"]["new"], 0)
        miss = dict(base)
        miss.pop(self.rows[0]["id"])
        self.assertEqual(ib.compare(self.rows, base, miss)["verdict"], "incomplete")

    def test_ledger_limits_candidates(self):
        with tempfile.TemporaryDirectory() as td:
            led = os.path.join(td, "ledger.jsonl")
            for i in range(3):
                ib.ledger_check_and_append({"digest": "d", "role": "candidate", "pred_sha256": f"s{i}"}, path=led)
            ib.ledger_check_and_append({"digest": "d", "role": "candidate", "pred_sha256": "s1"}, path=led)  # 同じ予測は数えない
            ib.ledger_check_and_append({"digest": "d", "role": "base", "pred_sha256": "b"}, path=led)
            with self.assertRaises(SystemExit):
                ib.ledger_check_and_append({"digest": "d", "role": "candidate", "pred_sha256": "s9"}, path=led)
            e = ib.ledger_check_and_append({"digest": "d", "role": "candidate", "pred_sha256": "s9"}, path=led,
                                           override="再評価の理由")
            self.assertEqual(e["override"], "再評価の理由")

    def test_predict_with_fake_student(self):
        """h2o_eval.run を通した予測 CLI の関数（本番と同じ並べ替え）を、偽の生徒で確かめる。"""
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import predict_independent_bench as pib
        from jevdistill.h2o_prompt import permute, row_to_question

        class Fake:
            def prepare(self, row):
                if "q" in row:
                    names, perm = list(row["q"]["criteria"]), list(range(len(row["gold"])))
                else:
                    q, perm = row_to_question(row)
                    names = list(q["criteria"]) if isinstance(q.get("criteria"), dict) else ["true", "false"]
                return {"n_tokens": 10, "perm": perm, "names": names, "label_key": list(range(len(perm))), "ids": [1, 2],
                        "gold": permute(row["gold"], perm)}

            def predict(self, prep, use_vision_cache=False):
                return [0.8 if g == 1.0 else 0.2 / (len(prep["gold"]) - 1) for g in prep["gold"]]

        rows = self.rows[:40]
        out = pib.predict(Fake(), rows)
        preds = {o["id"]: {"p": o["p"]} for o in out}
        rep, _ = ib.score(rows, preds)
        self.assertEqual(rep["overall"]["acc"], 1.0)


class TestLeakGuards(unittest.TestCase):
    def test_existing_overlap_and_guard(self):
        rows = text_rows()[:6]
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "data", "x"))
            ib.write_jsonl(os.path.join(td, "data", "x", "train.jsonl"),
                           [{"id": "t1", "state": rows[0]["state"], "question": rows[0]["question"]},
                            {"id": "t2", "state": "まったく別の文。" * 3, "question": "別の問い"}])
            os.makedirs(os.path.join(td, "data", "independent-bench"))
            ib.write_jsonl(os.path.join(td, "data", "independent-bench", "eval.jsonl"), rows)  # 自分自身は数えない
            idx = ib.existing_index(td, images=False)
            ov = ib.overlap_existing(rows, idx)
            self.assertEqual(ov["exact_text"], [rows[0]["id"]])
            self.assertGreaterEqual(ov["max_shared_shingle_frac"], 0.99)
            os.makedirs(os.path.join(td, "scripts"))
            with open(os.path.join(td, "scripts", "train_x.py"), "w") as fh:
                fh.write("DATA = 'data/independent-bench/v1/eval.jsonl'\n")
            self.assertEqual(ib.guard_scan(td), ["scripts/train_x.py"])

    def test_guard_scan_skips_reports_and_allows_guard_module(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "jevdistill"))
            with open(os.path.join(td, "jevdistill", "eval_guard.py"), "w") as fh:
                fh.write("PARTS = ('independent-bench',)\n")
            os.makedirs(os.path.join(td, "runs", "exp", "reports"))
            with open(os.path.join(td, "runs", "exp", "reports", "summary.json"), "w") as fh:
                fh.write('{"excluded": "data/independent-bench/v1/eval.jsonl"}')
            with open(os.path.join(td, "runs", "exp", "run_config.json"), "w") as fh:
                fh.write('{"train": "data/independent-bench/v1/eval.jsonl"}')
            self.assertEqual(ib.guard_scan(td), ["runs/exp/run_config.json"])

    def test_repo_code_does_not_reference_bench(self):
        self.assertEqual(ib.guard_scan(ROOT), [])


@unittest.skipUnless(HAVE_DRAW, "Pillow かヒラギノが無い")
class TestGenerated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.mkdtemp()
        cls.out = os.path.join(cls.td, "v1")
        ib.generate(cls.out, templates=small_templates(2), log=lambda *a: None)

    @classmethod
    def tearDownClass(cls):
        import shutil

        ib._chmod_tree(cls.td, writable=True)
        shutil.rmtree(cls.td)

    def test_manifest_and_checks(self):
        rows, man = ib.load_bench(self.out)
        self.assertEqual(ib.verify_manifest(self.out, rows, man), [])
        errs, warns, stats = ib.check_rows(rows, self.out, rerender_images=True)
        self.assertEqual(errs, [])
        for r in rows:
            if r["kind"] == "image":
                self.assertTrue(r["font"].startswith("ib_eval_fonts:"))
                self.assertTrue(r["heldout_template"])

    def test_image_pairs_identical_text(self):
        rows, _ = ib.load_bench(self.out)
        by = {}
        for r in rows:
            by.setdefault(r["pair_id"], []).append(r)
        for pid, (a, b) in by.items():
            if a["kind"] == "image":
                self.assertEqual((a["state"], a["q"]), (b["state"], b["q"]), pid)
                self.assertNotEqual(a["image_sha256"], b["image_sha256"], pid)

    def test_tamper_image_detected(self):
        rows, man = ib.load_bench(self.out)
        f = next(r for r in rows if r["kind"] == "image")["image_files"][0]
        fp = os.path.join(self.out, f)
        os.chmod(fp, 0o644)
        with open(fp, "ab") as fh:
            fh.write(b"x")
        try:
            self.assertTrue(any("画像" in e for e in ib.verify_manifest(self.out, rows, man)))
        finally:
            with open(fp, "rb+") as fh:
                data = fh.read()
                fh.seek(0)
                fh.write(data[:-1])
                fh.truncate()

    def test_tamper_image_path_and_extra_file_detected(self):
        rows, man = ib.load_bench(self.out)
        ims = [r for r in rows if r["kind"] == "image"]
        ims[0]["images"][0] = ims[2]["images"][0]
        self.assertTrue(any("images のパス" in e for e in ib.verify_manifest(self.out, rows, man)))
        extra = os.path.join(self.out, "img", "extra.png")
        with open(extra, "wb") as fh:
            fh.write(b"x")
        try:
            self.assertTrue(any("manifest に無い画像" in e for e in ib.verify_manifest(self.out)))
        finally:
            os.remove(extra)

    def test_calendar_events_inside_grid(self):
        t = ib.load_templates()["scr_calendar_slot"]
        rng = ib.rng_for(1, "cal")
        for k in range(300):
            for f in t.sample(rng, k):
                for _, a, b, _ in f["evs"] + [f["ev"]]:
                    self.assertTrue(9 * 60 <= a < b <= 18 * 60)

    def test_refuses_overwrite_and_is_deterministic(self):
        with self.assertRaises(SystemExit):
            ib.generate(self.out, templates=small_templates(2), log=lambda *a: None)
        out2 = os.path.join(self.td, "elsewhere", "v1")
        _, m2 = ib.generate(out2, templates=small_templates(2), log=lambda *a: None)
        _, m1 = ib.load_bench(self.out)
        self.assertEqual(m1["digest"], m2["digest"])


@unittest.skipUnless(os.path.exists(os.path.join(ib.DEFAULT_OUT, "manifest.json")), "固定版がまだ無い")
class TestFrozen(unittest.TestCase):
    def test_frozen_matches_manifest(self):
        rows, man = ib.load_bench(ib.DEFAULT_OUT)
        self.assertEqual(ib.verify_manifest(ib.DEFAULT_OUT, rows, man, FROZEN_DIGEST), [])
        self.assertEqual(man["rows"], 1000)
        self.assertEqual(man["usage"], "final_eval_only")


if __name__ == "__main__":
    unittest.main()
