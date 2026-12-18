"""dev 専用の問題族（日本語専門: ja_business / deadline）。標準ライブラリだけ。train / eval / 類題には使わない。

4 つの区分（eval_tags に付ける）: ja_calendar 営業日・暦 / ja_numeric 数値 / ja_regulation 規程 / ja_reading 一般読解。
1 ひな形 = 1 族 = 1 つの判定の規則。名前・数字・言い回しを変えただけのものを別の族に数えない。
元の dev の誤答（N 営業日前の締切・回数の上限・最も早い期限）と同じ規則は置かない。既存の問題文も写さない。

正解は truth(facts, shared) だけで決まり、文章は facts から描く。組の 2 問は判定に効く所だけが違う。
近道を作らないための決まり:
  - はい・いいえの問いは、決まりの側の値も組ごとに変え、同じ語がいつも同じ答えにならないようにする
  - 読解は、同じ語句を両方の問いに置いて、どれがどれに掛かるかだけを変える
  - 数の選択肢は、正解が大きい順の決まった位置に来ないように選ぶ（pick4）
人名・店・会社はすべて架空。休日は問題文に書いたものだけ（実際の祝日は関係しない）。
"""
from __future__ import annotations

import datetime as _dt

from .synth_core import Template, register
from .synth_text import SURNAMES, WD, md, noul_q

FAM = [("core",)]
DEV_SET = "v3"
CATEGORIES = {"ja_calendar": "deadline", "ja_numeric": "deadline", "ja_regulation": "ja_business", "ja_reading": "ja_business"}
Y = 2028
DAY = _dt.timedelta(days=1)


def reg(name, cat, qtype, pair, truth, render, note):
    def tagged(ctx, fam):
        return dict(pair(ctx.rng, ctx), tags=[cat])
    register(Template(name, CATEGORIES[cat], "text", qtype, FAM, tagged, truth, render, dev_only=True, dev_set=DEV_SET, note=note))


def people(r, n):
    return r.sample(SURNAMES, n)


def iso(d):
    return d.isoformat()


def D(s):
    return _dt.date.fromisoformat(s)


def rdate(r, lo=0, hi=330):
    return _dt.date(Y, 1, 5) + DAY * r.randint(lo, hi)


def pick4(r, a, b, wrong, near):
    """正解になりうる 2 つの値 a, b に、外れの値を 2 つ足す。よくある間違いの値 wrong を優先し、足りなければ near から。
    a, b の大きさの順位が片寄らないように、下・間・上に置く数を先に選ぶ。"""
    lo, hi = sorted((a, b))
    side = lambda x: 0 if x < lo else 1 if x < hi else 2  # noqa: E731
    zone = [[], [], []]
    for x in list(dict.fromkeys(wrong)) + r.sample(list(near), len(near)):
        if x not in (a, b) and x not in zone[side(x)]:
            zone[side(x)].append(x)
    pats = [p for p in ((0, 0, 2), (0, 1, 1), (0, 2, 0), (1, 0, 1), (1, 1, 0), (2, 0, 0)) if all(len(z) >= k for z, k in zip(zone, p))]
    pat = r.choice(pats)
    return sorted([a, b] + [x for z, k in zip(zone, pat) for x in z[:k]])


def date_options(r, a, b, wrong=()):
    """a, b, wrong は date。近くの日を外れに足す。"""
    o = lambda d: d.toordinal()  # noqa: E731
    lo, hi = sorted((o(a), o(b)))
    near = [lo - k for k in (1, 2, 3)] + [hi + k for k in (1, 2, 3)] + list(range(lo + 1, min(hi, lo + 6)))
    ds = [_dt.date.fromordinal(x) for x in pick4(r, o(a), o(b), [o(w) for w in wrong], near)]
    return [(iso(d), md(d)) for d in ds]


def int_options(r, a, b, wrong, step, fmt, floor=1):
    lo, hi = sorted((a, b))
    near = [lo - step * k for k in (1, 2, 3) if lo - step * k >= floor] + [hi + step * k for k in (1, 2, 3)]
    near += [x for x in range(lo + step, hi, step)][:6]
    return [(str(x), fmt(x)) for x in pick4(r, a, b, [w for w in wrong if w >= floor], near)]


def yen(x):
    return f"{x:,}円"


def add_months(d, n, clamp=False):
    k = d.month - 1 + n
    y, m = d.year + k // 12, k % 12 + 1
    last = ((_dt.date(y + m // 12, m % 12 + 1, 1)) - DAY).day
    return _dt.date(y, m, min(d.day, last) if clamp else d.day)


# ################################################################ 営業日・暦
# ---------------------------------------------------------------- 定休日と臨時休業を飛ばして前へ数える
def _ship(order, n, shut, extra):
    d, k = D(order), 0
    while k < n:
        d += DAY
        if d.weekday() != shut and iso(d) != extra:
            k += 1
    return d


def _a1_pair(r, ctx):
    order, n, shut = rdate(r), r.randint(3, 5), r.randrange(7)
    while order.weekday() == shut:
        order += DAY
    plain = _ship(iso(order), n, shut, "")
    inside = [order + DAY * k for k in range(1, (plain - order).days + 1) if (order + DAY * k).weekday() != shut]
    after = [plain + DAY * k for k in range(1, 6) if (plain + DAY * k).weekday() != shut]
    s = {"order": iso(order), "n": n, "shut": shut, "what": r.choice(["焼き菓子", "植木鉢", "手ぬぐい", "木のおもちゃ"])}
    va, vb = {"extra": iso(r.choice(inside))}, {"extra": iso(r.choice(after[:2]))}
    a, b = (_ship(s["order"], n, shut, v["extra"]) for v in (va, vb))
    return {"shared": s, "variants": [va, vb], "question": "この注文の品が店から発送されるのは何月何日か",
            "options": date_options(r, a, b, [order + DAY * n, order + DAY * (n - 1)])}


reg("dj_cal_ship_date", "ja_calendar", "choice", _a1_pair, lambda f, s: iso(_ship(s["order"], s["n"], s["shut"], f["extra"])),
    lambda f, s: (f"{s['what']}の通販の店では、注文の翌日を1日目とし、店が開いている日だけを数えて{s['n']}日目に発送する。"
                  f"店は毎週{WD[s['shut']]}曜が定休で、ほかの曜日は土日も開いている。\n"
                  f"注文が入ったのは{md(D(s['order']))}。このほか、{md(D(f['extra']))}は棚卸しのため臨時に休む。"),
    "定休日と臨時休業を飛ばして、開店日だけを前へ数える")


# ---------------------------------------------------------------- 休日に当たった振込日を前か後ろへずらす
def _a2_truth(f, s):
    d, step = D(s["pay"]), DAY if f["move"] == "later" else -DAY
    while d.weekday() >= 5 or iso(d) in s["off"]:
        d += step
    return iso(d)


def _a2_pair(r, ctx):
    while True:
        pay = _dt.date(Y, r.randint(1, 12), r.choice([10, 15, 20, 25]))
        if pay.weekday() >= 5:
            break
    fri, mon = pay - DAY * (pay.weekday() - 4), pay + DAY * (7 - pay.weekday())
    off = r.choice([fri, mon])
    s = {"pay": iso(pay), "off": [iso(off)], "who": r.choice(["配送の会社", "清掃の会社", "学習塾", "印刷所"])}
    va, vb = {"move": "earlier"}, {"move": "later"}
    return {"shared": s, "variants": [va, vb], "question": f"{pay.month}月分の給料が実際に振り込まれる日はどれか",
            "options": date_options(r, D(_a2_truth(va, s)), D(_a2_truth(vb, s)), [pay, fri, mon])}


reg("dj_cal_payday_shift", "ja_calendar", "choice", _a2_pair, _a2_truth,
    lambda f, s: (f"ある{s['who']}の給料日は毎月{D(s['pay']).day}日。銀行が休みの日（土曜・日曜・祝日）に重なった月は、"
                  f"{'その前で最も近い銀行の営業日に繰り上げて' if f['move'] == 'earlier' else 'その後で最も近い銀行の営業日に繰り下げて'}振り込む。\n"
                  f"{D(s['pay']).month}月は{D(s['pay']).day}日が{WD[D(s['pay']).weekday()]}曜で、{md(D(s['off'][0]))}は祝日になっている。"),
    "休日に重なった日を、決められた向きへ最も近い営業日までずらす")


# ---------------------------------------------------------------- 締め日と支払月
def _a3_truth(f, s):
    d = D(f["done"])
    return iso(add_months(_dt.date(d.year, d.month, s["pay"]), s["gap"] + (d.day > s["close"])))


def _a3_pair(r, ctx):
    close, m = r.choice([10, 15, 20, 25]), r.randint(1, 8)
    s = {"close": close, "gap": r.choice([1, 2]), "pay": r.choice([5, 8, 12, 18, 27]), "job": r.choice(["看板の塗り直し", "庭木の手入れ", "窓の清掃", "棚の組み立て"])}
    va = {"done": iso(_dt.date(Y, m, close - r.randint(0, 2)))}
    vb = {"done": iso(_dt.date(Y, m, close + r.randint(1, 3)))}
    k = s["gap"]
    base = _dt.date(Y, m, s["pay"])
    vals = pick4(r, k, k + 1, [], [x for x in (0, 1, 2, 3, 4, 5)])
    ds = [add_months(base, x) for x in vals]
    return {"shared": s, "variants": [va, vb], "question": "この作業の代金が支払われるのはいつか",
            "options": [(iso(d), f"{d.month}月{d.day}日") for d in ds]}


reg("dj_cal_closing_cycle", "ja_calendar", "choice", _a3_pair, _a3_truth,
    lambda f, s: (f"取引の約束: 作業が終わった日で区切り、毎月{s['close']}日に締めて、締めた月の{'翌月' if s['gap'] == 1 else '翌々月'}{s['pay']}日に支払う。"
                  f"締め日の当日に終わった作業はその月の締めに入れ、過ぎたものは次の月の締めに回す。支払日は曜日によって動かさない。\n"
                  f"{s['job']}が終わったのは{D(f['done']).month}月{D(f['done']).day}日だった。"),
    "作業日がどの締めに入るかを決め、そこから支払月を求める")


# ---------------------------------------------------------------- その月で何回目の曜日か
def _a4_pair(r, ctx):
    m, w = r.randint(1, 12), r.randrange(7)
    first = _dt.date(Y, m, 1)
    first += DAY * ((w - first.weekday()) % 7)
    ords = r.choice([[1, 3], [2, 4], [1, 4], [2, 3]])
    yes = r.choice(ords)
    no = r.choice([k for k in (1, 2, 3, 4) if k not in ords])
    s = {"ords": ords, "w": w, "what": r.choice(["古紙", "びんと缶", "古着", "金属の小物"])}
    return {"shared": s, "variants": [{"day": iso(first + DAY * 7 * (k - 1))} for k in (yes, no)],
            "question": noul_q(f"この日は{s['what']}の回収がある日か", f"この日は{s['what']}の回収がない日か")}


reg("dj_cal_nth_weekday", "ja_calendar", "noul", _a4_pair, lambda f, s: (D(f["day"]).day + 6) // 7 in s["ords"],
    lambda f, s: (f"町内の{s['what']}の回収は月に2回、第{s['ords'][0]}と第{s['ords'][1]}の{WD[s['w']]}曜にある。"
                  f"第何かは、その月に入ってから何回目の{WD[s['w']]}曜かで数える。\n回覧板を見た人が、{md(D(f['day']))}の朝に出せるかどうかを調べている。"),
    "その月で何回目の曜日かを日付から求め、決められた回と照らす")


# ---------------------------------------------------------------- 休みの違う 2 者がどちらも開いている最初の日
def _a5_truth(f, s):
    d = D(s["today"]) + DAY
    while d.weekday() in s["a"] or d.weekday() in f["b"]:
        d += DAY
    return iso(d)


def _a5_pair(r, ctx):
    today = rdate(r)
    s = {"today": iso(today), "a": sorted(r.sample(range(7), 2)), "names": r.sample(["工房", "倉庫", "診療所", "図書室", "研究室"], 2)}
    keep = r.randrange(7)
    while True:
        x, y = r.sample([k for k in range(7) if k != keep], 2)
        va, vb = {"b": sorted({keep, x})}, {"b": sorted({keep, y})}
        a, b = _a5_truth(va, s), _a5_truth(vb, s)
        if a != b:
            break
    return {"shared": s, "variants": [va, vb], "question": "両方が開いている日のうち、明日以降で最初に来るのはどれか",
            "options": date_options(r, D(a), D(b), [today + DAY, today + DAY * 2])}


def _wds(v):
    return "と".join(WD[k] + "曜" for k in v)


reg("dj_cal_common_open", "ja_calendar", "choice", _a5_pair, _a5_truth,
    lambda f, s: (f"{s['names'][0]}は毎週{_wds(s['a'])}に閉まり、{s['names'][1]}は毎週{_wds(f['b'])}に閉まる。それ以外の曜日はどちらも開いている。\n"
                  f"荷物の受け渡しには両方が開いている必要がある。今日は{md(D(s['today']))}。"),
    "2 者の休みの曜日を合わせ、どちらも開いている最初の日を探す")


# ---------------------------------------------------------------- 初日を数えるか数えないか
def _a6_pair(r, ctx):
    got = rdate(r)
    s = {"got": iso(got), "n": r.choice([7, 8, 10, 14, 20]), "what": r.choice(["浄水器", "羽毛布団", "英会話の教材", "健康器具"])}
    last = got + DAY * (s["n"] - 1)
    return {"shared": s, "variants": [{"first": "same"}, {"first": "next"}], "question": "取り消しを申し出られる最後の日はいつか",
            "options": date_options(r, last, last + DAY, [])}


reg("dj_cal_first_day_count", "ja_calendar", "choice", _a6_pair,
    lambda f, s: iso(D(s["got"]) + DAY * (s["n"] - (f["first"] == "same"))),
    lambda f, s: (f"{s['what']}の購入は、契約書を受け取ってから{s['n']}日のあいだなら取り消せる。日数は、"
                  f"{'受け取った当日を1日目' if f['first'] == 'same' else '受け取った日の翌日を1日目'}として、休みの日も含めて数える。\n"
                  f"契約書を受け取ったのは{md(D(s['got']))}。"),
    "起算日に当日を含めるかどうかで、期間の最後の日を決める")


# ---------------------------------------------------------------- 平日だけ進む当番の順番
def _weekdays_between(a, b):
    return sum((a + DAY * k).weekday() < 5 for k in range(1, (b - a).days + 1))


def _a7_truth(f, s):
    return s["names"][_weekdays_between(D(s["start"]), D(f["day"])) % len(s["names"])]


def _a7_pair(r, ctx):
    start = rdate(r)
    while start.weekday() >= 5:
        start += DAY
    far = [start + DAY * k for k in range(5, 16) if (start + DAY * k).weekday() < 5]
    x, y = r.sample(far, 2)
    s = {"start": iso(start), "names": people(r, 4), "duty": r.choice(["鍵の開け閉め", "花の水やり", "朝礼の司会", "受付の電話番"])}
    return {"shared": s, "variants": [{"day": iso(x)}, {"day": iso(y)}], "question": f"その日に{s['duty']}をするのは誰か",
            "options": [(n, n + "さん") for n in s["names"]]}


reg("dj_cal_duty_rotation", "ja_calendar", "choice", _a7_pair, _a7_truth,
    lambda f, s: (f"{s['duty']}は、{'、'.join(n + 'さん' for n in s['names'])}がこの順に1日ずつ受け持ち、最後の人の次は最初の人に戻る。"
                  f"土曜と日曜は当番を置かず、順番も進めない。\n{md(D(s['start']))}の当番は{s['names'][0]}さんだった。知りたいのは{md(D(f['day']))}の当番。"),
    "平日の数だけ順番を進め、人数で割った余りから当番を決める")


# ---------------------------------------------------------------- 同じ日がない月は末日に合わせる
def _a8_pair(r, ctx):
    while True:
        start = _dt.date(Y, r.choice([1, 3, 5, 7, 8, 10, 12]), r.choice([30, 31, 31]))
        n = r.randint(1, 6)
        a, b = add_months(start, n, True), add_months(start, n + 1, True)
        if a.day != start.day or b.day != start.day:
            break
    s = {"start": iso(start), "what": r.choice(["体験入会", "機械の貸し出し", "見習いの期間", "仮の登録"])}
    return {"shared": s, "variants": [{"n": n}, {"n": n + 1}], "question": f"{s['what']}が終わる日はどれか",
            "options": date_options(r, a, b, [a + DAY, b + DAY, start + DAY * 30 * n, start + DAY * 30 * (n + 1)])}


reg("dj_cal_month_end_clamp", "ja_calendar", "choice", _a8_pair, lambda f, s: iso(add_months(D(s["start"]), f["n"], clamp=True)),
    lambda f, s: (f"{s['what']}は、始めた日から数えて{f['n']}か月後の、日の数字が同じ日に終わる。その月に同じ数字の日がなければ、月の最後の日に終わる。\n"
                  f"始めた日は{Y}年{md(D(s['start']))}。{Y}年の2月は29日まである。"),
    "月を足し、同じ日がない月では末日に合わせる")


# ---------------------------------------------------------------- 開いている時間だけを数える
def _a9_due(t, hours, o, c):
    t, left = _dt.datetime.fromisoformat(t), hours * 60
    while True:
        end = t.replace(hour=c, minute=0)
        if t.weekday() < 5:
            room = int((end - t).total_seconds() // 60)
            if left <= room:
                return t + _dt.timedelta(minutes=left)
            left -= room
        t = (t + DAY).replace(hour=o, minute=0)


def _tkey(t):
    return t.isoformat(timespec="minutes")


def _a9_pair(r, ctx):
    d = rdate(r)
    while d.weekday() >= 5:
        d += DAY
    o, c = r.choice([(9, 17), (10, 18), (8, 16)])
    n = r.randint(3, 7)
    h1, h2 = sorted(r.sample(range(o + 1, c), 2))
    mm = r.choice([0, 20, 30, 40])
    vs = [{"at": _tkey(_dt.datetime(d.year, d.month, d.day, h, mm))} for h in (h1, h2)]
    s = {"n": n, "open": o, "close": c, "what": r.choice(["故障の連絡", "見学の申し込み", "忘れ物の問い合わせ"])}
    a, b = (_a9_due(v["at"], n, o, c) for v in vs)
    wrong = [_dt.datetime.fromisoformat(v["at"]) + _dt.timedelta(hours=n) for v in vs]
    near = [x + k * _dt.timedelta(hours=1) for x in (a, b) for k in (-2, -1, 1, 2)] + [x + k * DAY for x in (a, b) for k in (-1, 1, 2)]
    e = _dt.datetime(Y, 1, 1)
    m = lambda x: int((x - e).total_seconds() // 60)  # noqa: E731
    ts = [e + _dt.timedelta(minutes=x) for x in pick4(r, m(a), m(b), [], [m(x) for x in near if x.weekday() < 5 and o <= x.hour < c]
                                                      + [m(x) for x in wrong if x.hour < 24])] if a != b else [a, b]
    return {"shared": s, "variants": vs, "question": "遅くともいつまでに返事をすることになっているか",
            "options": [(_tkey(t), f"{md(t.date())} {t.hour}:{t.minute:02d}") for t in ts]} if a != b else \
        {"shared": s, "variants": vs, "question": "", "options": [(_tkey(a), "")]}


def _a9_render(f, s):
    t = _dt.datetime.fromisoformat(f["at"])
    return (f"窓口は平日の{s['open']}時から{s['close']}時まで開いていて、土日は閉まる。{s['what']}には、窓口が開いている時間だけを足し合わせて{s['n']}時間以内に返事をする。"
            f"閉まっている間は時間を止める。\n{s['what']}が届いたのは{md(t.date())}の{t.hour}:{t.minute:02d}。")


reg("dj_cal_service_hours", "ja_calendar", "choice", _a9_pair, lambda f, s: _tkey(_a9_due(f["at"], s["n"], s["open"], s["close"])), _a9_render,
    "窓口が開いている時間だけを足し、日や週末をまたいで返事の時刻を求める")


# ################################################################ 数値
# ---------------------------------------------------------------- 途中から単価が変わる料金
def _b1_truth(f, s):
    return str(min(f["n"], s["t"]) * s["p1"] + max(0, f["n"] - s["t"]) * s["p2"])


def _b1_pair(r, ctx):
    t, p1 = r.choice([10, 20, 30]), r.choice([40, 50, 60, 80])
    p2 = p1 - r.choice([10, 20])
    n = t + r.randint(2, 12)
    m = n + r.randint(1, 4)
    s = {"t": t, "p1": p1, "p2": p2, "what": r.choice(["写真の焼き増し", "名札の印刷", "案内状の封入"])}
    a, b = (int(_b1_truth({"n": x}, s)) for x in (n, m))
    return {"shared": s, "variants": [{"n": n}, {"n": m}], "question": f"{s['what']}の代金は全部でいくらか",
            "options": int_options(r, a, b, [n * p1, n * p2, m * p1, m * p2], p2, yen)}


reg("dj_num_tiered_price", "ja_numeric", "choice", _b1_pair, _b1_truth,
    lambda f, s: (f"{s['what']}の料金表: {s['t']}枚目までは1枚{s['p1']}円、{s['t'] + 1}枚目から先は1枚{s['p2']}円。安い単価は{s['t'] + 1}枚目以降の分にだけ使う。\n"
                  f"今回の枚数は{f['n']}枚。"),
    "境目までと境目から先を別の単価で計算して足す")


# ---------------------------------------------------------------- 割引を当てる順番
def _b2_truth(f, s):
    k = 100 - s["pct"]
    return str((s["price"] - s["off"]) * k // 100 if f["first"] == "off" else s["price"] * k // 100 - s["off"])


def _b2_pair(r, ctx):
    s = {"price": r.randint(4, 15) * 1000, "pct": r.choice([10, 20, 30]), "off": r.choice([300, 500, 800]),
         "what": r.choice(["鞄", "炊飯器", "上着", "電気スタンド"])}
    vs = [{"first": "off"}, {"first": "pct"}]
    a, b = (int(_b2_truth(v, s)) for v in vs)
    return {"shared": s, "variants": vs, "question": "レジで支払う金額はいくらか",
            "options": int_options(r, a, b, [s["price"] * (100 - s["pct"]) // 100, s["price"] - s["off"]], 50, yen)}


def _b2_render(f, s):
    pct, off = f"会員の{s['pct']}%引き", f"{s['off']}円の値引き券"
    x, y = (off, pct) if f["first"] == "off" else (pct, off)
    return (f"値札が{s['price']:,}円の{s['what']}を買う。{pct}と{off}の両方が使える。"
            f"この店では、先に{x}を当て、そこで出た金額に{y}を当てる。ほかにかかるお金はない。")


reg("dj_num_discount_order", "ja_numeric", "choice", _b2_pair, _b2_truth, _b2_render, "率の割引と定額の割引を、決められた順に当てる")


# ---------------------------------------------------------------- 端数が出たら 1 つ増やす（切り上げ）
def _b3_truth(f, s):
    seats = s["cap"] - (1 if s["driver_in"] else 0)
    return str(-(-f["n"] // seats))


def _b3_pair(r, ctx):
    s = {"cap": r.randint(5, 9), "driver_in": r.random() < 0.5, "who": r.choice(["見学の子ども", "大会の選手", "合唱団の団員"])}
    seats = s["cap"] - s["driver_in"]
    k = r.randint(4, 8)
    vs = [{"n": k * seats}, {"n": k * seats + r.randint(1, 2)}]
    return {"shared": s, "variants": vs, "question": "車は少なくとも何台いるか",
            "options": int_options(r, k, k + 1, [-(-vs[1]["n"] // (s["cap"] + (0 if s["driver_in"] else -1)))], 1, lambda x: f"{x}台")}


reg("dj_num_round_up_cars", "ja_numeric", "choice", _b3_pair, _b3_truth,
    lambda f, s: (f"{s['who']}{f['n']}人を、{s['cap']}人乗りの車に分けて1回で運ぶ。どの車にも運転する人が別に1人ずつ乗り、"
                  f"その人は{s['cap']}人の{'うちに数える' if s['driver_in'] else '中には数えない'}。"),
    "1 台に乗れる実際の人数で割り、端数を切り上げる")


# ---------------------------------------------------------------- 平均が目標に届くか
def _b4_pair(r, ctx):
    n = r.choice([3, 4])
    while True:
        target = r.randint(60, 85)
        past = [r.randint(target - 14, target + 14) for _ in range(n)]
        need = target * (n + 1) - sum(past)
        if target - 12 <= need <= 97:
            break
    s = {"target": target, "past": past, "what": r.choice(["実技", "聞き取り", "筆記", "面談"])}
    return {"shared": s, "variants": [{"last": need + r.randint(0, 2)}, {"last": need - r.randint(1, 3)}],
            "question": noul_q("この人は修了の条件を満たしたか", "この人は修了の条件に届かなかったか")}


reg("dj_num_average_reach", "ja_numeric", "noul", _b4_pair,
    lambda f, s: sum(s["past"]) + f["last"] >= s["target"] * (len(s["past"]) + 1),
    lambda f, s: (f"講座の修了の条件は、{s['what']}の試験{len(s['past']) + 1}回分の平均が{s['target']}点を下回らないこと。平均は丸めずに比べる。\n"
                  f"{len(s['past'])}回目までの点は順に{'点、'.join(map(str, s['past']))}点。最後の回は{f['last']}点だった。"),
    "すべての回の平均を出して、目標の点と比べる")


# ---------------------------------------------------------------- 件数でなく割合で比べる
def _b5_truth(f, s):
    return min(s["shops"], key=lambda k: f["t"][k][0] / f["t"][k][1])


def _b5_pair(r, ctx):
    shops = r.sample(["朝日店", "若葉店", "港店", "大通り店", "駅前店"], 3)
    s = {"shops": shops, "what": r.choice(["返品", "配達の遅れ", "予約の取り消し"])}
    want_trap = r.random() < 0.5
    while True:
        t = {k: [r.randint(4, 40), r.choice([50, 100, 200, 250, 400, 500])] for k in shops}
        a = _b5_truth({"t": t}, s)
        k = r.choice([x for x in shops if x != a])
        u = {x: list(v) for x, v in t.items()}
        u[k][0] = r.randint(1, 39)
        b = _b5_truth({"t": u}, s)
        rates = [sorted(v[0] / v[1] for v in w.values()) for w in (t, u)]
        few = [min(w, key=lambda x: w[x][0]) for w in (t, u)]
        if a != b and all(x[0] < 0.9 * x[1] and x[2] < 0.5 for x in rates) and ((few[0] != a) == want_trap):
            break
    return {"shared": s, "variants": [{"t": t}, {"t": u}], "question": f"{s['what']}の割合が最も低いのはどの店か",
            "options": [(k, k) for k in shops]}


reg("dj_num_lowest_rate", "ja_numeric", "choice", _b5_pair, _b5_truth,
    lambda f, s: f"先月の注文と、そのうちの{s['what']}の数。\n" + "\n".join(f"{k}: 注文{f['t'][k][1]}件、{s['what']}{f['t'][k][0]}件" for k in s["shops"]),
    "件数ではなく、母数で割った割合を比べる")


# ---------------------------------------------------------------- 単位をそろえて比べる
def _grams(x):
    return round(float(x[:-2]) * 1000) if x.endswith("kg") else int(x[:-1])


def _b6_truth(f, s):
    return (max if s["most"] else min)(s["items"], key=lambda k: _grams(f["w"][k]))


def _b6_pair(r, ctx):
    items = r.sample(["米の袋", "辞書", "工具箱", "鉄の鍋", "水筒", "植木の土"], 4)
    s = {"items": items, "most": r.random() < 0.5}

    def expr(g):
        return f"{g / 1000:g}kg" if r.random() < 0.5 else f"{g}g"
    while True:
        g = r.sample(range(600, 2600, 50), 4)
        w = {k: expr(x) for k, x in zip(items, g)}
        a = _b6_truth({"w": w}, s)
        k = r.choice([x for x in items if x != a])
        u = dict(w, **{k: expr(r.randrange(600, 2600, 50))})
        if len({_grams(x) for x in u.values()}) == 4 and _b6_truth({"w": u}, s) != a and len({x[-2:] == "kg" for x in w.values()}) == 2:
            break
    return {"shared": s, "variants": [{"w": w}, {"w": u}], "question": f"4つのうち、いちばん{'重い' if s['most'] else '軽い'}物はどれか",
            "options": [(k, k) for k in items]}


reg("dj_num_mixed_units", "ja_numeric", "choice", _b6_pair, _b6_truth,
    lambda f, s: "荷造りのために量った重さのメモ（量った人によって単位が違う）: " + "、".join(f"{k} {f['w'][k]}" for k in s["items"]) + "。",
    "単位をそろえてから大小を比べる")


# ---------------------------------------------------------------- 端数を 1 人が引き受ける割り勘
def _b7_truth(f, s):
    each = f["total"] // s["m"] // s["unit"] * s["unit"]
    return str(f["total"] - each * (s["m"] - 1))


def _b7_pair(r, ctx):
    s = {"m": r.randint(4, 9), "unit": r.choice([100, 500]), "name": people(r, 1)[0], "what": r.choice(["夕食代", "貸し切りバスの代金", "花束の代金"])}
    each = r.randint(3, 9) * s["unit"] + (1000 if s["unit"] == 100 else 0)
    rest = r.sample(range(1, s["m"] * s["unit"] // 100), 2)
    vs = [{"total": each * s["m"] + x * 100} for x in rest]
    a, b = (int(_b7_truth(v, s)) for v in vs)
    return {"shared": s, "variants": vs, "question": f"{s['name']}さんが出すのはいくらか",
            "options": int_options(r, a, b, [each, each + s["unit"]], 100, yen)}


reg("dj_num_bill_remainder", "ja_numeric", "choice", _b7_pair, _b7_truth,
    lambda f, s: (f"{s['what']}{f['total']:,}円を、{s['name']}さんを含む{s['m']}人で分ける。まず人数で等しく割り、{s['unit']}円に満たない端数は切り捨てて、"
                  f"{s['name']}さん以外の人から1人ずつ集める。集めた分で足りない残りは、すべて{s['name']}さんが出す。"),
    "切り捨てた 1 人分を人数分集め、残りを 1 人の負担として求める")


# ---------------------------------------------------------------- 何と比べた増減率か
def _pct(x):
    return "増減なし" if x == 0 else f"{abs(x)}%{'増' if x > 0 else '減'}"


def _b8_pair(r, ctx):
    while True:
        cur = [200, 300, 400, 500, 600, 800, 1000]
        prev, year = r.sample(cur, 2)
        p, q = r.sample([x for x in range(-60, 65, 5) if x], 2)
        if all(prev * x % 100 == 0 for x in (p, q)):
            break
    s = {"prev": prev, "year": year, "what": r.choice(["来館者", "貸出の冊数", "電話の本数"])}
    vs = [{"now": prev + prev * x // 100} for x in (p, q)]
    wrong = [round((v["now"] - b) * 100 / c) for v in vs for b, c in ((year, year), (prev, v["now"]))]
    lo, hi = min(p, q), max(p, q)
    near = [lo - 5 * k for k in (1, 2, 3) if lo - 5 * k > -95] + [hi + 5 * k for k in (1, 2, 3)] + list(range(lo + 5, hi, 5))
    vals = pick4(r, p, q, [w for w in wrong if -95 < w < 150], near)
    return {"shared": s, "variants": vs, "question": f"{s['what']}は、前の月と比べてどれだけ変わったか", "options": [(str(x), _pct(x)) for x in vals]}


reg("dj_num_change_rate", "ja_numeric", "choice", _b8_pair, lambda f, s: str((f["now"] - s["prev"]) * 100 // s["prev"]),
    lambda f, s: f"{s['what']}の記録。去年の6月は{s['year']}、今年の5月は{s['prev']}、今年の6月は{f['now']}。報告するのは今年の6月の分。",
    "比べる相手の値を選び、それを分母にして増減の率を求める")


# ---------------------------------------------------------------- 歩く時間を足して、乗れる便を選ぶ
def _hm(x):
    return f"{x // 60}:{x % 60:02d}"


def _b9_truth(f, s):
    return _hm(min(t for i, t in enumerate(s["deps"]) if i != s["skip"] and t >= f["arr"] + s["walk"]))


def _b9_pair(r, ctx):
    t0, deps = r.randint(7 * 60, 19 * 60), []
    for _ in range(5):
        t0 += r.randint(7, 16)
        deps.append(t0)
    s = {"deps": deps, "skip": r.randrange(5), "walk": r.randint(4, 12), "goal": r.choice(["動物園", "市民会館", "温泉", "空港"])}
    can = [i for i in range(5) if i != s["skip"]]
    i, j = r.sample(can, 2)

    def arr(i):
        prev = max([deps[k] for k in can if k < i], default=deps[0] - 12)
        return r.randint(max(prev + 1, deps[i] - 6), deps[i]) - s["walk"]
    return {"shared": s, "variants": [{"arr": arr(i)}, {"arr": arr(j)}], "question": f"最も早く乗れる{s['goal']}行きのバスは何時何分発か",
            "options": [(_hm(deps[k]), _hm(deps[k]) + "発") for k in can]}


reg("dj_num_bus_connection", "ja_numeric", "choice", _b9_pair, _b9_truth,
    lambda f, s: (f"駅前のバスの時刻: {'、'.join(map(_hm, s['deps']))}。このうち{_hm(s['deps'][s['skip']])}発は車庫に入る便で、{s['goal']}には行かない。ほかはすべて{s['goal']}に行く。\n"
                  f"列車は{_hm(f['arr'])}に駅に着き、ホームから乗り場まで歩いて{s['walk']}分かかる。乗り場に着いた時刻と同じ時刻に出る便にも乗れる。"),
    "到着に歩く時間を足し、行き先の合う便のうち最も早いものを選ぶ")


# ---------------------------------------------------------------- 使う回数で最も安い料金プランが変わる
def _b10_costs(n, s):
    return {k: a + b * n for k, (a, b) in s["plans"].items()}


def _b10_truth(f, s):
    c = _b10_costs(f["n"], s)
    return min(c, key=c.get)


def _b10_pair(r, ctx):
    names = r.sample(["すみれ", "もみじ", "つばき", "あおば"], 3)
    while True:
        p = r.choice([300, 400, 500])
        mid = r.choice([100, 150, 200])
        plans = [[0, p], [r.randint(8, 20) * 100, mid], [r.randint(25, 60) * 100, 0]]
        r.shuffle(plans)
        s = {"plans": dict(zip(names, plans)), "what": r.choice(["自習室", "温水プール", "貸し自転車"])}
        win = {}
        for n in range(2, 31):
            c = sorted(_b10_costs(n, s).values())
            if c[1] - c[0] >= 100:
                win.setdefault(_b10_truth({"n": n}, s), []).append(n)
        if len(win) == 3:
            break
    x, y = r.sample(sorted(win), 2)
    return {"shared": s, "variants": [{"n": r.choice(win[x])}, {"n": r.choice(win[y])}], "question": "この人の来月の支払いが最も少なくなる料金プランはどれか",
            "options": [(k, f"「{k}」") for k in names]}


def _plan_text(a, b):
    if not a:
        return f"基本料はなく、1回ごとに{b}円"
    return f"月に{a:,}円で、回数によらず追加なし" if not b else f"月の基本料{a:,}円に、1回ごとに{b}円"


reg("dj_num_cheapest_plan", "ja_numeric", "choice", _b10_pair, _b10_truth,
    lambda f, s: f"{s['what']}の料金プラン。" + "".join(f"「{k}」は{_plan_text(a, b)}。" for k, (a, b) in s["plans"].items()) + f"\nこの人は来月、{f['n']}回使うつもりでいる。",
    "回数を当てはめて各プランの合計を出し、最も安いものを選ぶ")


# ################################################################ 規程
# ---------------------------------------------------------------- 食い違う 2 つの決まりの優先順位
C1 = [("中庭の貸し切り", "時間", "続けて使う長さ"), ("展示室の観覧", "人", "一度に入る団体の人数"), ("工具の持ち出し", "日", "手元に置く長さ"), ("録音機の貸し出し", "台", "1人が借りる数")]


def _c1_pair(r, ctx):
    lo = r.randint(2, 6)
    hi = lo + r.randint(2, 5)
    x, y = r.choice([(lo, hi), (hi, lo)])
    s = {"t": r.randrange(len(C1)), "main": x, "sub": y, "use": r.randint(lo + 1, hi)}
    return {"shared": s, "variants": [{"top": "main"}, {"top": "sub"}],
            "question": noul_q("この使い方は決まりの上で許されるか", "この使い方は決まりに反するか")}


def _c1_render(f, s):
    t, u, what = C1[s["t"]]
    return (f"{t}について、館の規則には「{what}は{s['main']}{u}まで」、窓口の手引きには「{what}は{s['sub']}{u}まで」と書かれている。"
            f"2つの内容が食い違うときは、{'規則' if f['top'] == 'main' else '手引き'}のほうに従うと定められている。\n申し込みの内容: {what}は{s['use']}{u}。")


reg("dj_reg_conflict_priority", "ja_regulation", "noul", _c1_pair, lambda f, s: s["use"] <= s[f["top"]], _c1_render,
    "食い違う 2 つの文書のうち、優先すると決められたほうの上限を使う")


# ---------------------------------------------------------------- 改定をどの日付で切り替えるか
def _c2_pair(r, ctx):
    chg = _dt.date(Y, r.randint(3, 10), 1)
    s = {"chg": iso(chg), "basis": r.choice(["apply", "use"]), "what": r.choice(["合宿所", "貸し農園", "市営の駐輪場", "音楽室"])}
    before = lambda: chg - DAY * r.randint(1, 20)  # noqa: E731
    after = lambda: chg + DAY * r.randint(0, 12)  # noqa: E731
    if s["basis"] == "apply":
        use = chg + DAY * r.randint(25, 45)
        vs = [{"apply": iso(after()), "use": iso(use)}, {"apply": iso(before()), "use": iso(use)}]
    else:
        ap = chg - DAY * r.randint(30, 50)
        vs = [{"apply": iso(ap), "use": iso(after())}, {"apply": iso(ap), "use": iso(before())}]
    return {"shared": s, "variants": vs, "question": noul_q("この利用には、改めた後の料金がかかるか", "この利用は、改める前の料金で済むか")}


reg("dj_reg_revision_cutover", "ja_regulation", "noul", _c2_pair, lambda f, s: f[s["basis"]] >= s["chg"],
    lambda f, s: (f"{s['what']}の料金を{md(D(s['chg']))}に改める。{'申し込んだ日' if s['basis'] == 'apply' else '実際に使う日'}がこの日か、それより後のものから新しい料金とし、"
                  f"{'使う日がいつになるか' if s['basis'] == 'apply' else 'いつ申し込んだか'}は問わない。\n"
                  f"申し込んだのは{md(D(f['apply']))}、使うのは{md(D(f['use']))}。"),
    "改定の基準になる日付（申込日か利用日か）を選び、施行日と比べる")


# ---------------------------------------------------------------- 条件をいくつ満たせばよいか
C3 = [("奨学金に応募", [("県内に住んでいる", "県内に住んでいる", "県外に住んでいる"), ("成績の平均が4以上", "成績の平均は4.3", "成績の平均は3.6"), ("部活動か地域の活動を1年以上続けた", "地域の清掃を2年続けている", "部活動にも地域の活動にも入っていない")]),
      ("研究会で発表", [("会員になって半年以上", "会員になって1年", "会員になって2か月"), ("要旨を期日までに出した", "要旨は期日の前に出した", "要旨は期日を過ぎて出した"), ("指導する人の推薦がある", "指導者の推薦状がある", "指導者の推薦状はない")]),
      ("市民農園を更新", [("前の年の利用料を納めた", "前の年の利用料は納めた", "前の年の利用料は未納"), ("草取りの日に2回以上出た", "草取りの日には3回出た", "草取りの日には1回だけ出た"), ("区画の8割以上を耕している", "区画の9割を耕している", "区画の半分を耕している")])]


def _c3_pair(r, ctx):
    k = r.choice([1, 2, 3])
    on = r.sample(range(3), k)
    vs = [{"ok": [i in on for i in range(3)]}, {"ok": [i in on[1:] for i in range(3)]}]
    s = {"t": r.randrange(len(C3)), "k": k, "name": people(r, 1)[0]}
    t = C3[s["t"]][0]
    return {"shared": s, "variants": vs, "question": noul_q(f"{s['name']}さんは{t}できるか", f"{s['name']}さんは条件が足りず、{t}できないか")}


def _c3_render(f, s):
    t, cs = C3[s["t"]]
    k = {1: "のどれか1つに当てはまれば", 2: "のうち2つ以上に当てはまれば", 3: "の3つすべてに当てはまれば"}[s["k"]]
    return (f"{t}するための条件。「{'」「'.join(c[0] for c in cs)}」{k}よい。\n"
            f"{s['name']}さんの場合: {'。'.join(c[1] if ok else c[2] for c, ok in zip(cs, f['ok']))}。")


reg("dj_reg_k_of_n", "ja_regulation", "noul", _c3_pair, lambda f, s: sum(f["ok"]) >= s["k"], _c3_render,
    "当てはまる条件の数を数え、決められた数（1 つ・2 つ以上・すべて）に届くかを見る")


# ---------------------------------------------------------------- 不在のときに順に代わる
def _c4_truth(f, s):
    return next(x for x in s["chain"] if x not in f["away"])


def _c4_pair(r, ctx):
    roles = r.sample(["館長", "副館長", "事務長", "学芸主任", "警備主任"], 4)
    s = {"chain": roles, "shown": r.sample(roles, 4)}
    i, j = sorted(r.sample(range(4), 2))
    extra = [x for x in roles[j + 1:] if r.random() < 0.4]
    away = lambda k: [x for x in roles[:k]] + extra  # noqa: E731
    va = {"away": [x for x in away(j) if x != roles[i]]}
    return {"shared": s, "variants": [va, {"away": away(j)}], "question": "この日に閉館を決める役目を負うのは誰か",
            "options": [(x, x) for x in roles]}


reg("dj_reg_deputy_chain", "ja_regulation", "choice", _c4_pair, _c4_truth,
    lambda f, s: (f"大雪の日に閉館するかどうかは{s['chain'][0]}が決める。{s['chain'][0]}がいなければ{s['chain'][1]}、その人もいなければ{s['chain'][2]}、"
                  f"3人ともいなければ{s['chain'][3]}が代わって決める。\nこの日の出勤の表: "
                  + "、".join(f"{x}は{'休み' if x in f['away'] else '出勤'}" for x in s["shown"]) + "。"),
    "不在の人を飛ばして、代わりの順番をたどる")


# ---------------------------------------------------------------- 定義の中の定義をたどる
C5_IN = ["PDFの文書", "電子メール", "会員サイトの連絡欄", "チャットの文章", "留守番電話の録音", "ファクスの用紙"]


def _c5_pair(r, ctx):
    p = r.sample(C5_IN, 5)
    s = {"outer": p[0], "inner": p[1:3], "name": people(r, 1)[0], "what": r.choice(["退会の届け", "住所の変更", "役員の辞退"])}
    return {"shared": s, "variants": [{"by": r.choice(p[:3])}, {"by": r.choice(p[3:])}],
            "question": noul_q("この知らせは、会則でいう「文書による届け出」に当たるか", "この知らせは、会則でいう「文書による届け出」とは認められないか")}


reg("dj_reg_nested_definition", "ja_regulation", "noul", _c5_pair, lambda f, s: f["by"] == s["outer"] or f["by"] in s["inner"],
    lambda f, s: (f"会則の用語: 「文書」とは、{s['outer']}および「記録媒体」を指す。「記録媒体」とは、{s['inner'][0]}と{s['inner'][1]}を指す。ここに挙げたもののほかは、どちらにも含めない。\n"
                  f"{s['name']}さんは、{s['what']}を{f['by']}で会に知らせた。"),
    "用語の定義が別の用語を引いているとき、両方をたどって含まれるかを見る")


# ---------------------------------------------------------------- 何日前の取り消しかで変わる割合
def _c6_rate(days, s):
    return 0 if days >= s["d1"] else s["p1"] if days >= s["d2"] else s["p2"] if days >= 1 else 100


def _c6_truth(f, s):
    return str(s["price"] * _c6_rate((D(s["day"]) - D(f["cancel"])).days, s) // 100)


def _c6_pair(r, ctx):
    day = rdate(r, 40)
    d2 = r.randint(3, 6)
    s = {"day": iso(day), "price": r.randint(6, 40) * 1000, "d1": d2 + r.randint(4, 12), "d2": d2, "p1": r.choice([10, 20, 30]), "p2": r.choice([40, 50, 60]),
         "what": r.choice(["陶芸の体験", "釣り船", "山小屋", "写真の撮影会"])}
    b = r.choice([s["d1"], s["d2"], 1])
    return {"shared": s, "variants": [{"cancel": iso(day - DAY * b)}, {"cancel": iso(day - DAY * (b - 1))}], "question": "取り消しのために払うお金はいくらか",
            "options": [(str(s["price"] * p // 100), yen(s["price"] * p // 100)) for p in (0, s["p1"], s["p2"], 100)]}


reg("dj_reg_cancel_fee", "ja_regulation", "choice", _c6_pair, _c6_truth,
    lambda f, s: (f"{s['what']}の取り消し料: 予約した日の{s['d1']}日前までなら無料。それを過ぎて{s['d2']}日前までは代金の{s['p1']}%、さらに過ぎて前日までは{s['p2']}%、当日は全額。\n"
                  f"代金は{s['price']:,}円、予約した日は{md(D(s['day']))}。取り消しを伝えたのは{md(D(f['cancel']))}。"),
    "予約日までの日数を出し、当てはまる段階の割合を代金に掛ける")


# ---------------------------------------------------------------- 会議が成り立つ人数と、可決に要る賛成
def _c7_truth(f, s):
    return f["here"] * 2 > s["all"] and f["yes"] * s["den"] >= f["here"] * s["num"]


def _c7_pair(r, ctx):
    al = r.randint(12, 40)
    num, den = r.choice([(2, 3), (3, 4), (3, 5)])
    s = {"all": al, "num": num, "den": den, "what": r.choice(["会費の見直し", "祭りの日程", "倉庫の建て替え", "役員の定員"])}
    need = lambda h: -(-h * num // den)  # noqa: E731
    if ctx.pick("contrast", ["here", "yes"]) == "here":
        h = al // 2 + 1
        y = min(al // 2, need(h) + r.randint(0, 2))
        vs = [{"here": h, "yes": y}, {"here": al // 2, "yes": y}]
    else:
        h = r.randint(al // 2 + 1, al - 1)
        vs = [{"here": h, "yes": need(h)}, {"here": h, "yes": need(h) - 1}]
    return {"shared": s, "variants": vs, "question": noul_q("この議案は通ったことになるか", "この議案は通らなかったことになるか")}


reg("dj_reg_quorum_vote", "ja_regulation", "noul", _c7_pair, _c7_truth,
    lambda f, s: (f"自治会の総会は、会員の半数より多い人が出たときだけ成り立つ。議案は、成り立った総会で、出た人の{s['den']}分の{s['num']}以上が賛成すると通る。\n"
                  f"会員は{s['all']}人。{s['what']}の議案を出した総会には{f['here']}人が出て、{f['yes']}人が賛成した。"),
    "会議が成り立つ人数と、出席者に対する賛成の割合の両方を確かめる")


# ---------------------------------------------------------------- 古い分から使い、残りは 1 度だけ持ち越せる
def _c8_truth(f, s):
    return str(s["new"] - max(0, f["used"] - s["old"]))


def _c8_pair(r, ctx):
    old, new = r.randint(3, 8), r.randint(10, 18)
    s = {"old": old, "new": new, "name": people(r, 1)[0], "what": r.choice(["食事券", "入浴券", "コピー券"])}
    u = r.randint(old + 1, old + 6)
    v = r.choice([r.randint(1, old), r.randint(old + 1, old + new - 2)])
    vs = [{"used": u}, {"used": v}]
    a, b = (int(_c8_truth(x, s)) for x in vs)
    if a == b:
        return {"shared": s, "variants": [vs[0], vs[0]], "question": "", "options": [(str(a), "")]}
    return {"shared": s, "variants": vs, "question": "来年度に持ち越せるのは何枚か",
            "options": int_options(r, a, b, [old + new - u, old + new - v, new - u, new - v], 1, lambda x: f"{x}枚")}


reg("dj_reg_carry_over", "ja_regulation", "choice", _c8_pair, _c8_truth,
    lambda f, s: (f"{s['what']}は年度の初めに配られ、使い残しは次の年度に1度だけ持ち越せる。持ち越した分は、その年度の終わりに無効になる。使うときは、必ず古い年度の分から減らす。\n"
                  f"{s['name']}さんの今年度: 昨年度から持ち越した分が{s['old']}枚、新しく配られた分が{s['new']}枚。今年度に使ったのは合わせて{f['used']}枚。"),
    "古い分から減らし、今年度分の残りだけを来年度に回す")


# ---------------------------------------------------------------- 間が空くと数え直す回数
def _c9_count(days, k):
    c, last = 0, None
    for x in map(D, days):
        if last and add_months(last, k) <= x:
            c = 0
        c, last = c + 1, x
    return c


def _c9_pair(r, ctx):
    k, lim = r.choice([3, 4, 6]), 3
    d1 = _dt.date(Y - 1, r.randint(1, 6), r.randint(1, 27))
    near = lambda d: add_months(d, k) - DAY * r.randint(1, 25)  # noqa: E731
    far = lambda d: add_months(d, k) + DAY * r.randint(0, 25)  # noqa: E731
    day = lambda d: d if d.day <= 28 else d.replace(day=28)  # noqa: E731
    d2 = day(near(d1))
    if ctx.pick("contrast", ["last", "first"]) == "last":
        ok, ng = [d1, d2, near(d2)], [d1, d2, far(d2)]
    else:  # 1 回目が古すぎて、2 回目から数え直しになる
        d3 = near(d2)
        ok, ng = [d1, d2, d3], [add_months(d2, -k) - DAY * r.randint(0, 25), d2, d3]
    s = {"k": k, "lim": lim, "what": r.choice(["本の返し忘れ", "自転車の置き場所の違反", "無断の欠席"])}
    return {"shared": s, "variants": [{"days": [iso(d) for d in v]} for v in (ok, ng)],
            "question": noul_q("最後の注意によって、利用を止められることになるか", "最後の注意を受けた後も、まだ利用を続けられるか")}


reg("dj_reg_count_reset", "ja_regulation", "noul", _c9_pair, lambda f, s: _c9_count(f["days"], s["k"]) >= s["lim"],
    lambda f, s: (f"{s['what']}で注意を受け、その数が{s['lim']}回になると利用を止められる。ただ、前の注意から{s['k']}か月以上あいて次の注意を受けたときは、それまでの回数を消して1回目から数え直す。\n"
                  f"注意を受けた日: " + "、".join(f"{D(d).year}年{D(d).month}月{D(d).day}日" for d in f["days"]) + "。"),
    "間隔が空いたら回数を消しながら、順に数える")


# ################################################################ 一般読解
def san(n):
    return n + "さん"


# ---------------------------------------------------------------- 貸し借りの表現から持ち主を読む
D1_FORMS = {"a1": ("{a}は自分の{o}を、{b}に頼んで{c}へ貸し出した。", 0), "a2": ("{a}は、{b}に貸していた{o}を返してもらい、今度は{c}に貸した。", 0),
            "b1": ("{a}は、{b}から借りた{o}を{c}に又貸しした。", 1), "b2": ("{a}が{c}に使わせているのは、{b}に貸してもらった{o}だ。", 1),
            "c1": ("{a}は、{c}に貸してもらった{o}を{b}にも使わせた。", 2), "c2": ("{a}は、{b}が{c}から借りてきた{o}を使わせてもらった。", 2)}


def _d1_pair(r, ctx):
    s = {"p": people(r, 3), "o": r.choice(["傘", "脚立", "望遠鏡", "電卓", "延長コード"])}
    i, j = r.sample("abc", 2)
    return {"shared": s, "variants": [{"f": x + r.choice("12")} for x in (i, j)], "question": f"{s['o']}の持ち主は誰か",
            "options": [(n, san(n)) for n in s["p"]]}


reg("dj_read_lender", "ja_reading", "choice", _d1_pair, lambda f, s: s["p"][D1_FORMS[f["f"]][1]],
    lambda f, s: D1_FORMS[f["f"]][0].format(o=s["o"], **dict(zip("abc", map(san, s["p"])))) + f"{s['o']}は1つだけで、買い取った人はいない。",
    "貸す・借りる・貸してもらうの向きから、元の持ち主を読む")


# ---------------------------------------------------------------- 「それぞれ」の並びの対応と入れ替え
def _d2_map(f, s):
    m = dict(zip(s["p"], s["jobs"]))
    x, y = f["swap"]
    m[x], m[y] = m[y], m[x]
    return m


def _d2_pair(r, ctx):
    p = people(r, 4)
    s = {"p": p, "jobs": r.sample(["音響", "照明", "受付", "会計", "撮影", "誘導"], 4)}
    i = r.randrange(4)
    others = [x for x in range(4) if x != i]
    j, k = r.sample(others, 2)
    m = next(x for x in others if x not in (j, k))
    s["ask"] = s["jobs"][i]
    va = {"swap": r.sample([p[i], p[j]], 2)}
    vb = {"swap": r.sample([p[i], p[k]], 2)} if r.random() < 0.5 else {"swap": r.sample([p[j], p[m]], 2)}
    return {"shared": s, "variants": [va, vb], "question": f"最終的に{s['ask']}を受け持つのは誰か", "options": [(n, san(n)) for n in p]}


reg("dj_read_respectively", "ja_reading", "choice", _d2_pair, lambda f, s: next(k for k, v in _d2_map(f, s).items() if v == s["ask"]),
    lambda f, s: (f"学園祭の係は、{'、'.join(map(san, s['p']))}が、それぞれ{'、'.join(s['jobs'])}と決まった。"
                  f"その後、{san(f['swap'][0])}と{san(f['swap'][1])}だけが互いの係を取り替えた。"),
    "「それぞれ」の順番どおりに対応させ、その後の交換を当てはめる")


# ---------------------------------------------------------------- 見たこと・聞いたこと・予定・推測
D3_SUBJ = [("入口の看板", "立て終わった", "立てる"), ("名簿", "刷り上がった", "刷る"), ("体育館の床", "拭き終わった", "拭く"), ("舞台の幕", "付け替えた", "付け替える"),
           ("弁当", "配り終えた", "配る"), ("放送の機械", "直った", "直す")]
D3_KIND = [("saw", "自分で見て確かめた"), ("heard", "人から聞いて知った"), ("plan", "これから行うつもりだ"), ("guess", "確かめずに推し量っている")]


def _d3_say(i, kind, n):
    s, past, will = D3_SUBJ[i]
    return {"saw": f"{s}については、{past}様子をこの目で見てきた。", "heard": f"{s}はもう{past}と、さっき{n}が話していた。",
            "plan": f"{s}は、昼の休みが明けてから{will}ことにしている。", "guess": f"{s}は、音がしなくなったので{past}のだろう。"}[kind]


def _d3_pair(r, ctx):
    i, j = r.sample(range(len(D3_SUBJ)), 2)
    x, y = r.sample([k for k, _ in D3_KIND], 2)
    s = {"i": i, "j": j, "n": san(people(r, 1)[0]), "flip": r.random() < 0.5}
    return {"shared": s, "variants": [{"ki": x, "kj": y}, {"ki": y, "kj": x}],
            "question": f"書いた人は、{D3_SUBJ[i][0]}のことをどのような立場で書いているか", "options": D3_KIND}


def _d3_render(f, s):
    v = [_d3_say(s["i"], f["ki"], s["n"]), _d3_say(s["j"], f["kj"], s["n"])]
    return "準備の日誌から。" + "".join(reversed(v) if s["flip"] else v)


reg("dj_read_evidence_type", "ja_reading", "choice", _d3_pair, lambda f, s: f["ki"], _d3_render,
    "言い方から、見たこと・聞いたこと・予定・推測のどれかを、対象ごとに読み分ける")


# ---------------------------------------------------------------- だけ・しか・以外の範囲
D4_FORMS = {"only1": "会場に残ったのは{x}だけだった", "only2": "会場には{x}しか残らなかった",
            "but1": "{x}以外の全員が会場に残った", "but2": "先に帰ったのは{x}ただ1人だった"}


def _d4_pair(r, ctx):
    p = people(r, 4)
    q, o = r.sample(p, 2)
    s = {"p": p, "q": q, "form": r.choice(sorted(D4_FORMS))}
    return {"shared": s, "variants": [{"x": q}, {"x": o}], "question": noul_q(f"{san(q)}は会場に残っていたか", f"{san(q)}は先に帰っていたか")}


reg("dj_read_only_except", "ja_reading", "noul", _d4_pair, lambda f, s: (f["x"] == s["q"]) == s["form"].startswith("only"),
    lambda f, s: f"演奏会を手伝ったのは{'、'.join(map(san, s['p']))}の4人。終わった後は、残る人と先に帰る人に分かれた。{D4_FORMS[s['form']].format(x=san(f['x']))}。",
    "だけ・しか・以外が指す範囲から、ある人が含まれるかを読む")


# ---------------------------------------------------------------- 本当の理由と、関係のないできごと
D5 = ["講師が熱を出した", "近くで道路の工事が始まった", "申し込みが定員の半分にとどまった", "機材の一部が届かなかった", "館内で水がもれた", "チラシに誤字が見つかった", "向かいの店が閉まった"]


def _d5_pair(r, ctx):
    idx = r.sample(range(len(D5)), 3)
    s = {"what": r.choice(["料理の教室", "星を見る会", "詩の朗読会"]), "all": idx, "lead": r.randrange(2)}
    a = r.sample(idx, 3)
    b = [a[1], a[0], a[2]] if r.random() < 0.5 else [a[2], a[1], a[0]]
    return {"shared": s, "variants": [{"role": a}, {"role": b}], "question": f"{s['what']}が取りやめになった理由はどれか",
            "options": [(str(i), D5[i]) for i in idx]}


def _d5_render(f, s):
    why, no, later = (D5[i] for i in f["role"])
    x = f"前の週に{no}が、これは開くかどうかに響かなかった。"
    y = f"決め手になったのは、{why}ことだ。"
    return f"{s['what']}は取りやめになった。{x + y if s['lead'] else y + x}なお、{later}のは、取りやめを知らせた後のことである。"


reg("dj_read_real_cause", "ja_reading", "choice", _d5_pair, lambda f, s: str(f["role"][0]), _d5_render,
    "並んだできごとのうち、理由として書かれたものを、無関係なもの・後のできごとと見分ける")


# ---------------------------------------------------------------- 比べる文をつないで順位を出す
D6 = [("荷物", "重い", "重く"), ("部屋", "広い", "広く"), ("通学の道のり", "長い", "長く")]
D6_ASK = ["いちばん{adj}のは誰の{n}か", "2番目に{adj}のは誰の{n}か", "3つのうちで{adj}順の最後に来るのは誰の{n}か"]


def _d6_order(f, s):
    x, y, z = s["p"]
    return [z, x, y] if f["z"] == "top" else [x, y, z]


def _d6_pair(r, ctx):
    s = {"p": people(r, 3), "t": r.randrange(len(D6)), "ask": r.randrange(3), "w1": r.randrange(2), "w2": r.randrange(2)}
    n, adj, _ = D6[s["t"]]
    return {"shared": s, "variants": [{"z": "top"}, {"z": "low"}], "question": D6_ASK[s["ask"]].format(n=n, adj=adj),
            "options": [(k, san(k)) for k in r.sample(s["p"], 3)]}


def _d6_render(f, s):
    x, y, z = map(san, s["p"])
    n, adj, ku = D6[s["t"]]

    def more(a, b, w):
        return f"{a}の{n}は{b}の{n}より{adj}。" if w else f"{b}の{n}は{a}の{n}ほど{ku}ない。"
    second = more(z, x, s["w2"]) if f["z"] == "top" else more(y, z, s["w2"])
    return f"3人の{n}を比べた。{more(x, y, s['w1'])}{second}同じものはない。"


reg("dj_read_compare_chain", "ja_reading", "choice", _d6_pair, lambda f, s: _d6_order(f, s)[s["ask"]], _d6_render,
    "「より」「ほど〜ない」の 2 つの比較をつないで、3 者の順位を決める")


# ---------------------------------------------------------------- させる・してもらう・頼まれる
D7_FORMS = {"a1": ("{a}は{b}に頼まれ、{c}の代わりに{o}た。", 0), "a2": ("{a}は、{b}が{c}に任せるつもりだった仕事を引き受け、自ら{o}た。", 0),
            "b1": ("{a}は{b}に頼んで、{c}の代わりに{o}てもらった。", 1), "b2": ("{a}は{b}に、休んだ{c}の分まで{o}させた。", 1),
            "c1": ("{a}は{b}を通じて{c}に頼み、{o}てもらった。", 2), "c2": ("{a}は{b}に言われて、{c}に{o}させた。", 2)}


def _d7_pair(r, ctx):
    s = {"p": people(r, 3), "o": r.choice(["得意先へ見本を届け", "大家に事情を伝え", "業者へ鍵を預け", "会場の椅子を並べ"])}
    i, j = r.sample("abc", 2)
    return {"shared": s, "variants": [{"f": x + r.choice("12")} for x in (i, j)], "question": f"実際に{s['o']}たのは誰か",
            "options": [(n, san(n)) for n in s["p"]]}


reg("dj_read_causative_agent", "ja_reading", "choice", _d7_pair, lambda f, s: s["p"][D7_FORMS[f["f"]][1]],
    lambda f, s: "連絡帳の一文。" + D7_FORMS[f["f"]][0].format(o=s["o"], **dict(zip("abc", map(san, s["p"])))),
    "使役・受け身・「てもらう」の文で、動作をした本人を読む")


# ---------------------------------------------------------------- 印の意味を凡例で引く
D8_MEAN = ["卵を使っている", "予約した人だけが買える", "温めてから食べる", "持ち帰りができない"]
D8_MARK = ["＊", "※", "＃", "◎"]


def _d8_pair(r, ctx):
    s = {"items": r.sample(["栗の蒸し菓子", "豆のスープ", "芋のパイ", "柚子のゼリー", "胡麻の餅", "林檎のタルト"], 4), "marks": r.sample(D8_MARK, 4), "ask": r.randrange(4)}
    leg = r.sample(range(4), 4)  # 印 k の意味
    i = leg.index(s["ask"])
    j = r.choice([k for k in range(4) if k != i])
    other = list(leg)
    other[i], other[j] = other[j], other[i]
    return {"shared": s, "variants": [{"leg": leg}, {"leg": other}], "question": f"お品書きの中で、{D8_MEAN[s['ask']]}品はどれか",
            "options": [(x, x) for x in s["items"]]}


reg("dj_read_legend_marks", "ja_reading", "choice", _d8_pair, lambda f, s: s["items"][s["marks"].index(D8_MARK[f["leg"].index(s["ask"])])],
    lambda f, s: (f"お品書き: {'、'.join(x + m for x, m in zip(s['items'], s['marks']))}。\n"
                  f"印の説明: {'、'.join(f'{m}は{D8_MEAN[k]}品' for m, k in zip(D8_MARK, f['leg']))}。1つの品に付く印は1つだけで、その印の説明だけが当てはまる。"),
    "品に付いた印を凡例で引いて、条件に合う品を選ぶ")


# ---------------------------------------------------------------- 引用された意見が誰のものか
D9 = ["進めるべきだ", "見送るべきだ", "もう少し調べてから決めたい"]


def _d9_pair(r, ctx):
    s = {"p": people(r, 3), "ask": r.randrange(3), "plan": r.choice(["駐車場の拡張", "制服の廃止", "朝市の再開"]), "form": r.randrange(2)}
    a = r.sample(range(3), 3)
    i = a.index(s["ask"])
    j = r.choice([k for k in range(3) if k != i])
    b = list(a)
    b[i], b[j] = b[j], b[i]
    return {"shared": s, "variants": [{"v": a}, {"v": b}], "question": f"{s['plan']}について「{D9[s['ask']]}」と考えているのは誰か",
            "options": [(n, san(n)) for n in r.sample(s["p"], 3)]}


def _d9_render(f, s):
    (a, b, c), (x, y, z) = map(san, s["p"]), (D9[k] for k in f["v"])
    if s["form"]:
        return f"{s['plan']}をめぐる話し合い。{a}は、{y}という{b}の発言を引いたうえで、自分の考えは違い、{x}と述べた。{c}はどちらにも同意せず、{z}と話した。"
    return f"{s['plan']}をめぐる話し合い。{z}と言ったのは{c}である。これに対し{a}は、{b}が{y}と考えていることを紹介してから、自分としては{x}と答えた。"


reg("dj_read_whose_opinion", "ja_reading", "choice", _d9_pair, lambda f, s: s["p"][f["v"].index(s["ask"])], _d9_render,
    "引用した意見と本人の意見を区別して、ある意見の持ち主を読む")


# ---------------------------------------------------------------- 全体の否定と一部の否定
D10 = {"all": ["提出しなかった人は1人もいなかった", "提出していない人はいない"], "none": ["提出した人は1人もいなかった", "誰も提出しなかった"],
       "part": ["全員が提出したわけではなく、提出した人もいた", "提出した人もいれば、しなかった人もいた"]}
D10_ASK = {"complete": ("部員の全員が提出を済ませたといえるか", "部員の全員が提出を済ませたとはいえないか", ["all"]),
           "zero": ("集まった数は0だったといえるか", "集まった数は0ではなかったといえるか", ["none"]),
           "gap": ("提出を済ませていない部員がいるといえるか", "提出を済ませていない部員はいないといえるか", ["none", "part"])}


def _d10_pair(r, ctx):
    ask = r.choice(["complete", "complete", "zero", "gap"])
    yes = D10_ASK[ask][2]
    a, b = r.choice(yes), r.choice([k for k in D10 if k not in yes])
    s = {"ask": ask, "n": r.randint(6, 30), "what": r.choice(["合宿の感想文", "写真の使用の同意書", "楽器の点検表"])}
    return {"shared": s, "variants": [{"q": a, "i": r.randrange(2)}, {"q": b, "i": r.randrange(2)}], "question": noul_q(*D10_ASK[ask][:2])}


reg("dj_read_quantifier_negation", "ja_reading", "noul", _d10_pair, lambda f, s: f["q"] in D10_ASK[s["ask"]][2],
    lambda f, s: f"{s['what']}は、部員{s['n']}人の1人ずつが出すことになっていた。締め切りの後で部長が数えたところ、{D10[f['q']][f['i']]}。",
    "全部の否定・一部の否定・二重の否定を区別して、言えることを判断する")
