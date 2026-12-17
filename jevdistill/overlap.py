"""評価データ（JEVal）との重複検査と、教師分布の検査（2026-12-17 追加）。

schema.content_key は「状況＋問い」の完全一致だけを見る。JEVal は同じ元データでも問いの書き方が違う
（中国語の指示文、opt_1 形式など）ので、次の3つで重複を探す。どれか1つでも当たれば重複とみなす。
  1. exact_state:    状況の本文（英数字・漢字だけを小文字で並べたもの）が完全に一致（12字以上）
  2. exact_question: 問い（同上）が完全に一致（30字以上、JEVal の中で1回しか出ない問いに限る。定型文を外す）
  3. shingle:        状況・問いのそれぞれ（選択肢は含めない。JEVal 側の問いは1回しか出ないものだけ）に、JEVal と共通の長い断片がある
                     （SHINGLE 字の断片を JEVal 側は STRIDE 字おきに索引。共通部分が SHINGLE+STRIDE-1 字以上あれば必ず当たる）
                     JEVal の3問以上に出る断片は定型文として使わない。
"""
from __future__ import annotations

import math
import re

_KEEP = re.compile(r"[^\w]+", re.UNICODE)
SHINGLE = 80
STRIDE = 20
MIN_STATE = 12
MIN_QUESTION = 30
BOILERPLATE = 3


def norm(s: str) -> str:
    return _KEEP.sub("", str(s or "")).replace("_", "").lower()


def _texts(rec):
    return [norm(rec.get("state", "")), norm(rec.get("question", ""))]


class OverlapIndex:
    def __init__(self, jeval, shingle=True):
        self.ids = [r["id"] for r in jeval]
        self.state = {}
        qcount, qfirst = {}, {}
        for i, r in enumerate(jeval):
            s = norm(r.get("state"))
            if len(s) >= MIN_STATE:
                self.state.setdefault(s, i)
            q = norm(r.get("question"))
            if len(q) >= MIN_QUESTION:
                qcount[q] = qcount.get(q, 0) + 1
                qfirst.setdefault(q, i)
        self.question = {q: qfirst[q] for q, n in qcount.items() if n == 1}
        self.use_shingle = shingle
        self.sh = {}
        if shingle:
            seen_in = {}
            for i, r in enumerate(jeval):
                st, q = _texts(r)
                # 問いは JEVal の中で1回しか出ないものだけ索引する（定型の指示文は位置がずれると定型と見抜けないため）
                texts = [st] + ([q] if q in self.question else [])
                local = set()
                for t in texts:
                    for p in range(0, max(0, len(t) - SHINGLE + 1), STRIDE):
                        local.add(hash(t[p:p + SHINGLE]))
                for h in local:
                    seen_in[h] = seen_in.get(h, 0) + 1
                    self.sh.setdefault(h, i)
            for h, n in seen_in.items():
                if n >= BOILERPLATE:
                    del self.sh[h]
            self.n_boiler = sum(1 for n in seen_in.values() if n >= BOILERPLATE)
        self.last_jeval_id = None

    def describe(self):
        return {"exact_state_min_chars": MIN_STATE, "exact_question_min_chars": MIN_QUESTION,
                "shingle_chars": SHINGLE if self.use_shingle else None, "jeval_stride": STRIDE,
                "guaranteed_detect_common_span_chars": SHINGLE + STRIDE - 1,
                "boilerplate_if_in_jeval_items": BOILERPLATE,
                "indexed_shingles": len(self.sh), "boilerplate_shingles_ignored": getattr(self, "n_boiler", 0),
                "normalization": "英数字・漢字など（\\w）だけ残して小文字化。空白・記号は捨てる"}

    def match(self, rec):
        """重複なら方法名、なければ None。"""
        s = norm(rec.get("state"))
        if len(s) >= MIN_STATE and s in self.state:
            self.last_jeval_id = self.ids[self.state[s]]
            return "exact_state"
        q = norm(rec.get("question"))
        if q in self.question:
            self.last_jeval_id = self.ids[self.question[q]]
            return "exact_question"
        if self.use_shingle and self.sh:
            sh = self.sh
            for t in _texts(rec):
                for p in range(0, len(t) - SHINGLE + 1):
                    j = sh.get(hash(t[p:p + SHINGLE]))
                    if j is not None:
                        self.last_jeval_id = self.ids[j]
                        return "shingle"
        return None


def check_targets(rows, tol=1e-3):
    """教師分布（target）が確率として正しいか。件数と問題のある行を返す。"""
    bad, n, ent, top = [], 0, 0.0, 0.0
    by_type = {}
    for r in rows:
        t = r.get("target")
        n += 1
        by_type[r["type"]] = by_type.get(r["type"], 0) + 1
        ok = (isinstance(t, list) and len(t) == len(r.get("options") or [])
              and all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in t)
              and abs(sum(t) - 1.0) <= tol)
        if not ok:
            bad.append(r.get("id"))
            continue
        ent += -sum(v * math.log(v) for v in t if v > 0)
        top += max(t)
    good = n - len(bad)
    return {"rows": n, "bad": len(bad), "bad_ids": bad[:20], "by_type": by_type,
            "mean_entropy_nats": ent / good if good else None,
            "mean_top_prob": top / good if good else None}
