"""専門 LoRA（image / operation / ja）の自動改善サイクル。mlx も torch も import しない。ネットワークに出ない。

1 巡（round）の段階（順番は固定。前の段階が終わっていないと次へ進めない）:
  analyze  … train の予測だけを採点し、誤答・過信の弱点を抽出する（dev / eval の予測が混ざっていたら止める）
  remedial … 弱点の train 行から類題を作り（make_remedial_balanced。synth_score.make_remedial と同じ規則で、choice の
              正解位置を回す版）、品質監査（ルールの正解の再計算・族の分離・
              対照ペア・偏り）と漏洩検査（dev / eval / 既存の評価セットとの内容・族・本文・画像の重なり）をする
  plan     … 学習用の書き出し（synth_score.export。dev / eval を含めない）と、再現可能な学習計画（argv・入力の sha256・
              コードの sha256・seed）を作る。plan_sha256 が計画の指紋
  approve  … ユーザーの了承。plan_sha256 と run 名を打ち込んだときだけ通る。1 回の了承で学習は 1 回だけ
  train    … 了承済みの計画だけを実行する（--execute のときだけ。既定は表示だけ）か、手で回した結果を register で登録する
  evaluate … dev で基準（incumbent）と比べる: 正答率・ペア正答率・確率（NLL / Brier / ECE / p_gold）・退行
              （分野・ひな形・タグごとの低下、正解→誤答の反転、ペアの崩れ）と、改善の根拠（独立な問題族の数・族ごとの
              正答数の差の符号反転による正確検定・改善した族のひな形の数）。判定は 3 つ:
                rejected … 退行か、改善なし（正答率が上がらない）
                held     … 退行は無く正答率も上がったが、根拠が足りない（dev の族が少ない・改善した族が少ない・p が大きい・
                           1 つのひな形だけ）。保留の理由を hold.json に書き、候補は書かない
                candidate… すべて通り、ルーター（expert_router）の検査も通ったときだけ候補 JSON を書く
                           （模擬のサイクルでは simulated_candidate.json）
  予測の受け取り … predict_lora_synth.py が書く出どころの記録（<予測>.prov.json。pred_provenance）を照合する:
              基盤と adapter の内容の sha256・推論の条件（基準と候補で同じ、かつ決めた条件）・入力の行ごとの sha256・
              予測ファイルの sha256。記録が無い・欄の不足・古い形式・別の候補の予測・入力の違い・予測の欠け・模擬の予測
              （本物のサイクルで）は断る（状態は変えない）。書き換えと、eval の予測の混入は halt。mtime には頼らない

守ること:
  - 本番に自動で反映しない。候補 JSON（{"schema_version":1,"expert","adapter_dir","adapter_sha256","status":"candidate"}）を
    作業フォルダに書くだけ。ルーターの設定・models/・runs/ には書かない
  - 模擬（simulation）のサイクル（試験用の runs_root・基盤、または simulation=true）は candidate.json を書かない。
    合格しても simulated_candidate.json（{"simulated": true, "candidate": 候補と同じ形}。このままではルーターは受け取らない）と
    round の status "simulated_candidate" だけ
  - eval（最終評価）は読まない・予測を受け付けない。dev は比較にだけ使い、教材・best 選びには使わない
    （学習の best 選びは既存の screens-v3 dev / dev-ja。生成した dev / eval は --holdout で学習から外すための一覧としてだけ渡す）
  - 教師は生成ルール（label_source="rule"）だけ。Jev / Gemini Decision の出力が紛れていたら止める
  - 本番学習（train_h2o_student.py）が動いている間は学習を始めない
  - 再開: 段階ごとに出力の sha256 を state.json に記録し、開くたびに照合する。途中で落ちた段階は *.incomplete-<時刻> に退避して
    やり直す。異常（照合の不一致・漏洩・予測の欠け・学習の失敗など）は halted に記録して以後の操作を止める（clear-halt で解除）
  - 監査記録: audit.jsonl（1 行 1 件、直前の行の hash を含む連鎖。改ざん・切り詰めを verify で見つける）

手順と既定値は IMPROVEMENT_CYCLE.md。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from collections import defaultdict

from . import expert_router as router  # 候補の形と adapter の互換の検査だけに使う（登録簿には触らない。標準ライブラリだけ）
from . import pred_provenance as prov
from . import synth_core as core

SCHEMA = "improvement-cycle-v2"
CANDIDATE_SCHEMA_VERSION = 1
EXPERTS = {
    "image": ("screen", "state_change"),
    "operation": ("action", "safety"),
    "ja": ("ja_business", "deadline"),
}
STAGES = ("analyze", "remedial", "plan", "approve", "train", "evaluate")
TERMINAL = ("candidate", "simulated_candidate", "held", "rejected", "no_weakness", "no_remedial")
DEFAULT_RUNS_ROOT = os.path.join(core.ROOT, "runs", "h2o-student")
DEFAULT_BASE_MODEL = os.path.join(core.ROOT, "models", "h2o-lightning-4b-8bit")
DEFAULT_SOURCES = "aqua,cmexam,commonsenseqa,mathqa,medmcqa,qasc,winogrande," + core.SOURCE
FORBIDDEN_TEACHER = re.compile(r"jev|gemini", re.I)
TEACHER_FIELDS = ("source", "label_source", "target_kind", "teacher", "target_source", "teacher_model")
# 計画の argv に cycle が決めて入れる引数。--train-arg で上書きさせない
RESERVED_TRAIN_FLAGS = {"--name", "--train", "--screens", "--screens-dev", "--screens-holdout", "--holdout", "--dev-ja",
                        "--ja-eval", "--licenses", "--sources", "--resume", "--seed", "--model"}
TRAIN_CODE = ("scripts/train_h2o_student.py", "jevdistill/h2o_student.py", "jevdistill/grouping.py",
              "jevdistill/h2o_select.py", "jevdistill/h2o_prompt.py", "jevdistill/train_guard.py")

DEFAULTS = {
    "seed": 20261218,
    "overconf": 0.8,           # 誤答で最大の確率がこれ以上なら過信
    "max_missing": 0.0,        # train の予測の欠けの許容割合（既定は欠けたら止める）
    "per_item": 2,             # 弱点 1 組あたりの類題の組数
    "max_sources": 200,        # 1 巡で類題の元にする行の上限
    "max_per_template": 30,    # ひな形ごとの上限（1 つのひな形に偏らせない）
    "max_rounds": 5,
    "existing": "light",       # 既存の評価セットとの重なりの検査（none / light / heavy）
    "with_base": True,         # 既存の教材（v2 train・screens-v3 train）を先頭に連結する
    "text_target": "rule_soft",
    "sources": DEFAULT_SOURCES,
    "train_args": [],          # train_h2o_student.py に足す引数（--steps など。RESERVED_TRAIN_FLAGS は不可）
    "runs_root": DEFAULT_RUNS_ROOT,
    "base_model": DEFAULT_BASE_MODEL,
    "max_tokens": 4096,        # 予測の max_tokens（予測の記録と一致しなければ受け付けない）
    "simulation": False,       # true で模擬のサイクル（candidate.json を書かない）。runs_root・base_model が既定でなくても模擬
    "base_screens_dev": os.path.join(core.ROOT, "data", "screens-v3", "dev.jsonl"),
    "base_dev_ja": os.path.join(core.ROOT, "data", "dev-ja", "dev_ja.jsonl"),
    "base_screens_holdout": os.path.join(core.ROOT, "data", "screens-v3", "eval.jsonl"),
    "base_text_holdout": [os.path.join(core.ROOT, "data", "v2", f) for f in ("val.jsonl", "val_kl.jsonl")],
    "base_text": os.path.join(core.ROOT, "data", "v2", "train.jsonl"),
    "base_screens": os.path.join(core.ROOT, "data", "screens-v3", "train.jsonl"),
    # 比較の合格条件（候補 − 基準）
    "min_acc_gain": 0.02,      # 正答率はこれ以上、かつ 0 より大きく上がること（0 より大きく届かなければ保留）
    # 改善の根拠（届かなければ保留）。独立な単位 = 対照ペア・同じ族・族の鍵を共有する行をまとめた「族」
    "min_dev_families": 20,    # dev の独立な族の数の下限（小さい dev では判定しない）
    "min_gain_families": 5,    # 改善した族の数 − 悪化した族の数 の下限
    "family_alpha": 0.05,      # 族ごとの正答数の差の符号反転による正確検定（片側）の p がこれ未満
    "min_gain_templates": 2,   # 改善した族のひな形の数の下限（1 つのひな形だけの改善は保留）
    "pair_tol": 0.0,           # ペア正答率の低下の許容
    "nll_tol": 0.02,
    "brier_tol": 0.01,
    "ece_tol": 0.03,
    "group_tol": 0.05,         # 分野・ひな形・タグごとの正答率の低下の許容
    "min_group_n": 8,          # これより少ない区分は退行の判定に使わない（報告はする）
    "max_lost_ratio": 0.05,    # 基準で正解・候補で誤答の行の割合の上限
    "max_lost_pair_ratio": 0.05,
    "mcnemar_alpha": None,     # 数値を入れると行単位の McNemar p < alpha も要る（届かなければ保留。行は独立でないので既定は報告だけ）
}


class CycleError(Exception):
    """使い方の誤り・前提が整っていない（状態は変えない。halt しない）。"""


class CycleHalt(Exception):
    """異常。halted に記録して以後の操作を止める。"""


# ---------------------------------------------------------------- 小道具
def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canon(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def atomic_write_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_jsonl(path, rows):
    tmp = f"{path}.tmp-{os.getpid()}"
    core.write_jsonl(tmp, rows)
    os.replace(tmp, path)


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def file_sha(path) -> str:
    return core.file_sha256(path)


def tree_shas(root) -> dict:
    """フォルダの中の全ファイルの sha256（root からの相対パス → sha）。"""
    out = {}
    for d, _ds, fs in os.walk(root):
        for f in sorted(fs):
            p = os.path.join(d, f)
            out[os.path.relpath(p, root)] = file_sha(p)
    return dict(sorted(out.items()))


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def running_trainings() -> list:
    """動いている train_h2o_student.py（本番学習を含む）。ps で見るだけ。"""
    try:
        out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=20).stdout
    except Exception as e:  # noqa: BLE001
        raise CycleError(f"ps で学習の有無を確かめられない（{e!r}）。確かめられないので学習を始めない")
    res = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and "train_h2o_student.py" in parts[1] and int(parts[0]) != os.getpid():
            res.append({"pid": int(parts[0]), "command": parts[1][:300]})
    return res


def subprocess_runner(argv, cwd, env, log_path):
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"# {now()} {' '.join(argv)}\n")
        lf.flush()
        p = subprocess.run(argv, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return p.returncode


def text_of(r) -> str:
    if "question" in r:
        return r.get("question") or ""
    q = r.get("q")
    return q.get("instructions", "") if isinstance(q, dict) else ""


def teacher_violations(rows, limit=20) -> list:
    """Jev / Gemini Decision の出力が教師として紛れていないか。"""
    bad = []
    for r in rows:
        for k in TEACHER_FIELDS:
            v = r.get(k)
            if isinstance(v, str) and FORBIDDEN_TEACHER.search(v):
                bad.append({"id": r.get("id"), "field": k, "value": v[:80]})
                break
        if len(bad) >= limit:
            break
    return bad


class ProtectedKeys:
    """dev / eval（と任意で既存の評価セット）の鍵。教材に 1 つでも当たれば漏洩。"""

    def __init__(self, rows, existing=None):
        self.ids, self.keys, self.nk, self.img = set(), set(), set(), set()
        for r in rows:
            self.ids.add(r["id"])
            self.keys |= set(r.get("family_keys") or ()) | set(r.get("content_keys") or ())
            if not r.get("images"):
                self.nk.add(core.norm_key(r.get("state", ""), text_of(r)))
            self.img |= set(r.get("image_sha256") or ())
        self.existing = existing  # core.existing_eval_keys の戻り（None で見ない）

    def hits(self, rows, limit=50) -> list:
        bad = []
        ex = self.existing
        for r in rows:
            kinds = []
            if r.get("id") in self.ids:
                kinds.append("id")
            if r.get("split") in ("dev", "eval"):
                kinds.append("split")
            ks = set(r.get("family_keys") or ()) | set(r.get("content_keys") or ())
            if ks & self.keys:
                kinds.append("family_or_content")
            if not r.get("images") and core.norm_key(r.get("state", ""), text_of(r)) in self.nk:
                kinds.append("text")
            if set(r.get("image_sha256") or ()) & self.img:
                kinds.append("image")
            if ex is not None:
                if ks & ex["fam"]:
                    kinds.append("existing_family")
                if not r.get("images") and core.norm_key(r.get("state", ""), text_of(r)) in ex["nk"]:
                    kinds.append("existing_text")
                if set(r.get("image_sha256") or ()) & ex["img"]:
                    kinds.append("existing_image")
            if kinds:
                bad.append({"id": r.get("id"), "kinds": kinds})
                if len(bad) >= limit:
                    break
        return bad


def mcnemar_p(b: int, c: int) -> float:
    """McNemar の正確検定（両側）。b = 基準だけ正解、c = 候補だけ正解。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def signflip_p(diffs) -> float:
    """対応のある正確な並べ替え検定（符号反転・片側）。diffs は独立な単位ごとの差（候補 − 基準の正答数。整数）。

    帰無仮説（差の符号は五分五分）の下で、全 2^k 通りの符号の付け方のうち、和が観測値以上になる割合。
    差がすべて ±1 なら符号検定と同じ。差 0 の単位は情報が無いので除く。"""
    ds = [int(d) for d in diffs if int(d) != 0]
    if not ds:
        return 1.0
    obs = sum(ds)
    dist = {0: 1}
    for d in ds:
        a = abs(d)
        nxt = defaultdict(int)
        for s, c in dist.items():
            nxt[s + a] += c
            nxt[s - a] += c
        dist = nxt
    return sum(c for s, c in dist.items() if s >= obs) / 2 ** len(ds)


def independent_units(rows) -> dict:
    """行 id → 独立な単位（族）。対照ペア（pair_id）・同じ族（family）・族の鍵（family_keys）を 1 つでも共有する行を
    同じ単位にまとめる（union-find。保守的: 迷ったら同じ単位）。"""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for r in rows:
        node = "id:" + str(r["id"])
        find(node)
        if r.get("pair_id"):
            union(node, "pair:" + str(r["pair_id"]))
        if r.get("family"):
            union(node, "family:" + str(r["family"]))
        for k in r.get("family_keys") or ():
            union(node, "fk:" + str(k))
    roots = {str(r["id"]): find("id:" + str(r["id"])) for r in rows}
    # 単位の名前は、含まれる行の id の最小（決定的）
    name = {}
    for i, root in sorted(roots.items()):
        name.setdefault(root, i)
    return {i: name[root] for i, root in roots.items()}


# ---------------------------------------------------------------- 本体
class Cycle:
    def __init__(self, work):
        self.work = os.path.abspath(work)
        self.state_path = os.path.join(self.work, "state.json")
        self.audit_path = os.path.join(self.work, "audit.jsonl")
        self.lock_path = os.path.join(self.work, ".lock")
        self.state = None
        self._locked = False

    # ------------------------------------------------------------ 作成
    @classmethod
    def init(cls, work, dataset, expert, *, name=None, domains=None, baseline_adapter=None, baseline_dev_pred=None,
             config=None):
        if expert not in EXPERTS:
            raise CycleError(f"expert は {'|'.join(EXPERTS)} のどれか: {expert}")
        domains = tuple(domains) if domains else EXPERTS[expert]
        for d in domains:
            if d not in core.DOMAINS:
                raise CycleError(f"分野の名前が違う: {d}")
        cfg = dict(DEFAULTS)
        for k, v in (config or {}).items():
            if k not in DEFAULTS:
                raise CycleError(f"知らない設定: {k}")
            cfg[k] = v
        if cfg["existing"] not in ("none", "light", "heavy"):
            raise CycleError("existing は none / light / heavy")
        _check_train_args(cfg["train_args"])
        work = os.path.abspath(work)
        if os.path.exists(work) and os.listdir(work):
            raise CycleError(f"{work} には既に中身がある（再開なら init ではなく status / 各段階のコマンド）")
        dataset = os.path.abspath(dataset)
        ds = _dataset_fingerprint(dataset)
        name = name or re.sub(r"[^A-Za-z0-9_.-]+", "-", os.path.basename(work)).strip("-") or "cycle"
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,60}", name):
            raise CycleError(f"name は英数字と _ . - で 60 文字まで: {name}")
        by = core.load_dataset(dataset)
        train = [r for r in by.get("train", []) if r.get("domain") in domains]
        dev = [r for r in by.get("dev", []) if r.get("domain") in domains]
        if not train or not dev:
            raise CycleError(f"{expert}（{','.join(domains)}）の train か dev が空: train {len(train)} / dev {len(dev)}")
        # 基盤モデルの内容の指紋（予測の出どころの照合に使う。ファイルの更新時刻には頼らない）
        try:
            bfp = prov.model_fingerprint(cfg["base_model"])
        except prov.ProvenanceError as e:
            raise CycleError(str(e)) from e
        base_model = {k: bfp[k] for k in ("dir", "sha256", "n_files")}
        simulation = bool(cfg["simulation"]) or os.path.abspath(cfg["runs_root"]) != DEFAULT_RUNS_ROOT \
            or os.path.abspath(cfg["base_model"]) != DEFAULT_BASE_MODEL
        baseline = {"kind": "base", "label": "base:" + os.path.basename(cfg["base_model"])}
        if baseline_adapter:
            ad = os.path.abspath(baseline_adapter)
            st = os.path.join(ad, "adapters.safetensors")
            if not os.path.exists(st) or not os.path.exists(os.path.join(ad, "adapter_config.json")):
                raise CycleError(f"基準の adapter に adapters.safetensors か adapter_config.json がない: {ad}")
            baseline = {"kind": "adapter", "label": "adapter:" + ad, "adapter_dir": ad, "adapter_sha256": file_sha(st),
                        "adapter_config_sha256": file_sha(os.path.join(ad, "adapter_config.json"))}
        os.makedirs(work, exist_ok=True)
        self = cls(work)
        self._acquire()
        try:
            views = os.path.join(work, "views")
            os.makedirs(os.path.join(views, "train"))
            os.makedirs(os.path.join(views, "dev"))
            core.write_jsonl(os.path.join(views, "train", "train.jsonl"), train)
            core.write_jsonl(os.path.join(views, "dev", "dev.jsonl"), dev)
            self.state = {
                "schema": SCHEMA, "name": name, "expert": expert, "domains": list(domains), "created": now(),
                "dataset": ds, "config": cfg, "views": tree_shas(views), "base_model": base_model,
                "simulation": simulation,
                "baseline": baseline, "incumbent": dict(baseline, round=0, dev_pred=None),
                "rounds": [], "halted": None, "audit_head": None, "audit_n": 0,
                "code_sha256": _code_shas(),
            }
            self._audit("init", detail={"expert": expert, "domains": list(domains), "dataset": dataset, "name": name,
                                        "train_rows": len(train), "dev_rows": len(dev), "baseline": baseline,
                                        "base_model_sha256": base_model["sha256"], "simulation": simulation,
                                        "config_sha256": sha_bytes(canon(cfg))})
            if baseline_dev_pred:
                self._set_incumbent_dev_pred(baseline_dev_pred, dev)
            self._save()
        except BaseException as e:
            # 始められなかった: ここで作ったものだけ片付ける（work は空か無かった）。同じ場所で init し直せる
            shutil.rmtree(os.path.join(work, "views"), ignore_errors=True)
            for n in ("audit.jsonl", "state.json", "baseline_pred_dev.jsonl", prov.prov_path("baseline_pred_dev.jsonl")):
                if os.path.exists(os.path.join(work, n)):
                    os.unlink(os.path.join(work, n))
            if isinstance(e, CycleHalt):
                raise CycleError(str(e)) from e
            raise
        finally:
            self._release()
        return self

    # ------------------------------------------------------------ 開く・ロック・照合
    def open(self, allow_halted=False):
        if not os.path.exists(self.state_path):
            raise CycleError(f"{self.work} に state.json がない（先に init）")
        self._acquire()
        try:
            self.state = _load_json(self.state_path)
            if self.state.get("schema") != SCHEMA:
                # 古い版の作業フォルダには書き込まない（halt も記録しない）
                raise CycleError(f"state.json の schema が違う: {self.state.get('schema')}（今は {SCHEMA}。新しい作業フォルダで init）")
            self.verify_audit()
            if self.state.get("halted") and not allow_halted:
                h = self.state["halted"]
                raise CycleError(f"止まっている（{h['t']} {h.get('stage')}: {h['reason']}）。原因を確かめてから clear-halt")
            if not self.state.get("halted"):
                self._verify_inputs()
                self._cleanup_incomplete()
        except CycleHalt as e:
            self._halt(str(e), "open")
            self._release()
            raise
        except BaseException:
            self._release()
            raise
        return self

    def close(self):
        self._release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._release()

    def _acquire(self):
        if self._locked:
            return
        for _ in range(2):
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                os.write(fd, json.dumps({"pid": os.getpid(), "t": now()}).encode())
                os.close(fd)
                self._locked = True
                return
            except FileExistsError:
                try:
                    info = _load_json(self.lock_path)
                    pid = int(info.get("pid", -1))
                except Exception:  # noqa: BLE001
                    pid = -1
                if pid > 0 and _pid_alive(pid):
                    raise CycleError(f"別のプロセス（pid {pid}）がこのサイクルを使っている")
                os.unlink(self.lock_path)  # 落ちたプロセスの残り
                self._stale_lock = pid
        raise CycleError("ロックを取れない")

    def _release(self):
        if self._locked:
            try:
                os.unlink(self.lock_path)
            except FileNotFoundError:
                pass
            self._locked = False

    def _verify_inputs(self):
        ds = self.state["dataset"]
        cur = _dataset_fingerprint(ds["root"])
        if cur["sha256"] != ds["sha256"]:
            diff = sorted(k for k in set(cur["sha256"]) | set(ds["sha256"]) if cur["sha256"].get(k) != ds["sha256"].get(k))
            raise CycleHalt(f"元のデータセットが init のときと違う: {diff}")
        if tree_shas(os.path.join(self.work, "views")) != self.state["views"]:
            raise CycleHalt("views/（expert の train / dev の写し）が init のときと違う")
        for rd in self.state["rounds"]:
            for st_name, st in rd["stages"].items():
                for rel, sha in (st.get("outputs") or {}).items():
                    p = os.path.join(self.work, rel)
                    if not os.path.exists(p) or file_sha(p) != sha:
                        raise CycleHalt(f"round {rd['n']} の {st_name} の出力が記録と違う: {rel}")
        inc = self.state["incumbent"]
        if inc.get("kind") == "adapter":
            p = os.path.join(inc["adapter_dir"], "adapters.safetensors")
            if not os.path.exists(p) or file_sha(p) != inc["adapter_sha256"]:
                raise CycleHalt(f"基準（incumbent）の adapter が記録と違う: {inc['adapter_dir']}")
            pc = os.path.join(inc["adapter_dir"], "adapter_config.json")
            if inc.get("adapter_config_sha256") and (not os.path.exists(pc) or file_sha(pc) != inc["adapter_config_sha256"]):
                raise CycleHalt(f"基準（incumbent）の adapter_config.json が記録と違う: {inc['adapter_dir']}")

    def _cleanup_incomplete(self):
        stale = getattr(self, "_stale_lock", None)
        if stale is not None:
            self._audit("stale_lock_removed", detail={"pid": stale})
            self._stale_lock = None
        rd = self._current_round()
        if rd is None:
            return
        base = self._round_dir(rd["n"])
        for st_name in STAGES:
            d = os.path.join(base, st_name)
            if os.path.isdir(d) and st_name not in rd["stages"]:
                moved = f"{d}.incomplete-{time.strftime('%Y%m%d-%H%M%S')}"
                os.rename(d, moved)
                self._audit("incomplete_moved", rd["n"], st_name, {"to": os.path.relpath(moved, self.work)})
        self._save()

    # ------------------------------------------------------------ 監査記録
    def _audit(self, event, round_=None, stage=None, detail=None):
        entry = {"seq": self.state["audit_n"], "t": now(), "event": event, "round": round_, "stage": stage,
                 "detail": detail or {}, "prev": self.state["audit_head"]}
        entry["hash"] = sha_bytes(canon(entry))
        with open(self.audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.state["audit_head"] = entry["hash"]
        self.state["audit_n"] += 1
        return entry

    def verify_audit(self):
        prev, n = None, 0
        lines = []
        if os.path.exists(self.audit_path):
            with open(self.audit_path, encoding="utf-8") as f:
                lines = [ln for ln in f if ln.strip()]
        for line in lines:
            e = json.loads(line)
            h = e.pop("hash", None)
            if e.get("prev") != prev or e.get("seq") != n or sha_bytes(canon(e)) != h:
                raise CycleHalt(f"audit.jsonl の {n} 件目の連鎖が合わない（改ざんか破損）")
            prev, n = h, n + 1
        if n != self.state.get("audit_n") or prev != self.state.get("audit_head"):
            raise CycleHalt(f"audit.jsonl の件数・末尾が state.json と合わない（{n} 件 / 記録 {self.state.get('audit_n')} 件）")
        return n

    def _save(self):
        atomic_write_json(self.state_path, self.state)

    def _halt(self, reason, stage=None):
        if self.state is None:
            return
        rd = self._current_round()
        self.state["halted"] = {"t": now(), "reason": str(reason)[:2000], "stage": stage, "round": rd["n"] if rd else None}
        try:
            self._audit("halt", rd["n"] if rd else None, stage, {"reason": str(reason)[:2000]})
        except CycleHalt:
            pass
        self._save()

    def clear_halt(self, note):
        if not note:
            raise CycleError("clear-halt には理由（--note）が要る")
        h = self.state.get("halted")
        if not h:
            raise CycleError("止まっていない")
        # 照合が通る状態でなければ解除しない（原因を直さずに解除させない）
        self._verify_inputs()
        self.state["halted"] = None
        self._audit("clear_halt", h.get("round"), h.get("stage"), {"was": h, "note": note})
        self._save()

    # ------------------------------------------------------------ 段階の実行の枠
    def run_stage(self, stage, fn, *args, **kw):
        """fn を実行する。CycleHalt と想定外の例外は halt に記録してから投げ直す。"""
        try:
            return fn(*args, **kw)
        except CycleError as e:
            # 断った操作も記録する（状態は変えない）
            rd = self._current_round()
            self._audit("refused", rd["n"] if rd else None, stage, {"reason": str(e)[:500]})
            self._save()
            raise
        except CycleHalt as e:
            self._halt(str(e), stage)
            raise
        except Exception as e:  # noqa: BLE001
            self._halt(f"想定外の例外: {e!r}", stage)
            raise CycleHalt(f"想定外の例外で止めた: {e!r}") from e

    def _round_dir(self, n):
        return os.path.join(self.work, f"round-{n:03d}")

    def _current_round(self):
        rs = (self.state or {}).get("rounds") or []
        return rs[-1] if rs else None

    def _require(self, stage):
        """今の round で stage を実行してよいか確かめ、round を返す。"""
        rd = self._current_round()
        if rd is None or rd.get("status") in TERMINAL:
            raise CycleError("進行中の round がない（analyze で始める）")
        i = STAGES.index(stage)
        for prev in STAGES[:i]:
            if prev not in rd["stages"]:
                raise CycleError(f"round {rd['n']}: 先に {prev} が要る")
        if stage in rd["stages"]:
            raise CycleError(f"round {rd['n']}: {stage} は済んでいる（やり直すなら redo --stage {stage}）")
        return rd

    def _finish_stage(self, rd, stage, outputs_dir=None, detail=None, extra_outputs=()):
        outs = {}
        if outputs_dir:
            for rel, sha in tree_shas(outputs_dir).items():
                outs[os.path.relpath(os.path.join(outputs_dir, rel), self.work)] = sha
        for p in extra_outputs:
            outs[os.path.relpath(p, self.work)] = file_sha(p)
        rd["stages"][stage] = {"done": now(), "outputs": dict(sorted(outs.items())), "detail": detail or {}}
        self._audit(f"{stage}_done", rd["n"], stage, dict(detail or {}, n_outputs=len(outs)))
        self._save()

    def _end_round(self, rd, status, detail=None):
        rd["status"] = status
        rd["ended"] = now()
        self._audit("round_end", rd["n"], None, dict(detail or {}, status=status))
        self._save()

    def _remedial_files(self, upto):
        out = []
        for rd in self.state["rounds"]:
            if rd["n"] > upto:
                continue
            p = os.path.join(self._round_dir(rd["n"]), "remedial", "rows", "train.jsonl")
            if "remedial" in rd["stages"] and os.path.exists(p):
                out.append(p)
        return out

    def _views(self):
        rd = lambda s: core.read_jsonl(os.path.join(self.work, "views", s, f"{s}.jsonl"))  # noqa: E731
        return rd("train"), rd("dev")

    def _full_dataset(self):
        return core.load_dataset(self.state["dataset"]["root"])

    def _protected(self, with_existing=True):
        by = self._full_dataset()
        rows = by.get("dev", []) + by.get("eval", [])
        ex = None
        if with_existing and self.state["config"]["existing"] != "none":
            ex = core.existing_eval_keys(heavy=self.state["config"]["existing"] == "heavy")
        return ProtectedKeys(rows, ex), {r["id"] for r in by.get("dev", [])}, {r["id"] for r in by.get("eval", [])}

    # ------------------------------------------------------------ 予測の出どころ
    @staticmethod
    def _model_spec(m):
        """incumbent / 登録した adapter → 照合に使う adapter の指紋（元の 8bit なら None）。"""
        if m.get("kind") == "base":
            return None
        return {"adapters_sha256": m["adapter_sha256"], "config_sha256": m.get("adapter_config_sha256"),
                "dir": m.get("adapter_dir")}

    def _load_pred(self, path, what, manifest_path=None):
        """予測と出どころの記録を読む（中身が記録どおりか・決めた推論の条件か）。戻り (manifest, pred_rows)。"""
        if not path or not os.path.exists(path):
            raise CycleError(f"{what}の予測ファイルが無い: {path}")
        try:
            man, rows = prov.load_verified(path, manifest_path)
        except prov.ProvenanceError as e:
            if e.kind == "tampered":
                raise CycleHalt(f"{what}の予測: {e}") from e
            raise CycleError(f"{what}の予測を受け付けない（{e.kind}）: {e}") from e
        if man.get("simulated") and not self.state.get("simulation"):
            raise CycleError(f"{what}の予測は模擬（simulated=true。{man.get('student')}）。本物のサイクルでは受け付けない")
        bad = prov.check_inference(man, model_dir=self.state["base_model"]["dir"], max_tokens=self.state["config"]["max_tokens"])
        if bad:
            raise CycleError(f"{what}の予測の推論の条件が合わない: " + " / ".join(bad[:5]))
        return man, rows

    def _match_pred(self, what, man, rows, expected_rows, model, forbid_ids=()):
        """このモデル（基盤 ＋ adapter）・この入力の予測か。違えば断る（状態は変えない）。"""
        bad = prov.check_against(man, rows, expected_rows=expected_rows, model_sha256=self.state["base_model"]["sha256"],
                                 adapter=self._model_spec(model), forbid_ids=forbid_ids)
        if bad:
            raise CycleError(f"{what}の予測が期待と合わない（取り違え・古い予測）: " + " / ".join(bad[:5]))

    @staticmethod
    def _copy_pred(src, dst, man):
        """予測と出どころの記録を作業フォルダに写し、写しが照合したもの（man）と同じか確かめる。"""
        shutil.copyfile(src, dst)
        shutil.copyfile(prov.prov_path(src), prov.prov_path(dst))
        try:
            got, _rows = prov.load_verified(dst)
        except prov.ProvenanceError as e:
            raise CycleHalt(f"写した予測が記録と合わない（写す間に変わった）: {e}") from e
        if got != man:
            raise CycleHalt(f"照合した後に予測が差し替わった: {src}")

    def _pred_ref(self, path, man):
        """incumbent の dev 予測の控え（次の巡で使い回す）。"""
        return {"path": os.path.relpath(path, self.work), "sha256": man["output"]["sha256"],
                "manifest_sha256": man["manifest_sha256"]}

    # ------------------------------------------------------------ 1) analyze
    def analyze(self, pred_path, model_label=None):
        return self.run_stage("analyze", self._analyze, pred_path, model_label)

    def _analyze(self, pred_path, model_label):
        from . import synth_score as sc

        rd = self._current_round()
        if rd is not None and rd.get("status") not in TERMINAL:
            if "analyze" in rd["stages"]:
                raise CycleError(f"round {rd['n']} は進行中（{self.next_step()['stage']} の段階）")
        else:
            if len(self.state["rounds"]) >= self.state["config"]["max_rounds"]:
                raise CycleError(f"max_rounds（{self.state['config']['max_rounds']}）に達した")
            rd = {"n": len(self.state["rounds"]) + 1, "started": now(), "status": "running", "stages": {},
                  "incumbent": {k: v for k, v in self.state["incumbent"].items() if k != "dev_pred"}}
            self.state["rounds"].append(rd)
            self._audit("round_start", rd["n"], None, {"incumbent": rd["incumbent"]})
            self._save()
        inc_label = self.state["incumbent"]["label"]
        if model_label and model_label != inc_label:
            raise CycleError(f"予測のモデル {model_label} が今の基準 {inc_label} と違う（弱点は基準のモデルで測る）")
        train_rows, _dev = self._views()
        for p in self._remedial_files(rd["n"] - 1):
            train_rows += [r for r in core.read_jsonl(p) if r.get("domain") in self.state["domains"]]
        allowed = {r["id"] for r in train_rows}
        man, prow = self._load_pred(pred_path, "train ")
        preds = _as_preds(prow)
        _pk, dev_ids, eval_ids = self._protected(with_existing=False)
        leaked = sorted({str(r["id"]) for r in prow} & (dev_ids | eval_ids))
        if leaked:
            raise CycleHalt(f"train の予測に dev / eval の予測が {len(leaked)} 件混ざっている（例 {leaked[:3]}）。"
                            "弱点は train の予測だけから取る")
        unknown = sorted({str(r["id"]) for r in prow} - allowed)
        if unknown:
            raise CycleError(f"この expert の train に無い id の予測が {len(unknown)} 件ある（例 {unknown[:3]}）")
        # 基準のモデル（基盤 ＋ incumbent の adapter）で、この train（＋前の巡の類題）を予測したものか
        self._match_pred("train ", man, prow, train_rows, self.state["incumbent"], forbid_ids=dev_ids | eval_ids)
        cfg = self.state["config"]
        rep, per = sc.score({"train": train_rows}, preds, overconf=cfg["overconf"])
        miss = rep["train"]["missing"]
        if miss > cfg["max_missing"] * len(train_rows):
            raise CycleHalt(f"train の予測が {miss}/{len(train_rows)} 件欠けている（許容 {cfg['max_missing']}）")
        mist = [m for m in sc.mistakes(per, "train") if m["reason"] != "missing"]
        weak = _weakness(per, mist)
        sel = _select(mist, cfg["max_sources"], cfg["max_per_template"])
        d = os.path.join(self._round_dir(rd["n"]), "analyze")
        os.makedirs(d)
        self._copy_pred(pred_path, os.path.join(d, "pred_train.jsonl"), man)
        atomic_write_jsonl(os.path.join(d, "mistakes.jsonl"), sel)
        brief = {k: v for k, v in rep["train"].items() if not k.startswith("by_")}
        atomic_write_json(os.path.join(d, "weakness.json"), {
            "round": rd["n"], "model": inc_label, "pred": os.path.abspath(pred_path), "pred_sha256": man["output"]["sha256"],
            "overconf": cfg["overconf"], "train": brief, "by_domain": rep["train"]["by_domain"],
            "by_template": rep["train"]["by_template"], "by_tag": rep["train"]["by_tag"], "weak_templates": weak,
            "mistakes": len(mist), "selected": len(sel),
            "by_reason": _count(m["reason"] for m in mist),
            "provenance": {"manifest_sha256": man["manifest_sha256"], "model_sha256": man["model"]["sha256"],
                           "adapter": man["adapter"], "simulated": man["simulated"], "inference": man["inference"]}})
        det = {"pred_sha256": man["output"]["sha256"], "rows": len(train_rows), "acc": brief["acc"], "mistakes": len(mist),
               "overconfident": brief["overconfident"], "selected": len(sel), "model": inc_label,
               "pred_manifest_sha256": man["manifest_sha256"], "simulated_pred": man["simulated"]}
        self._finish_stage(rd, "analyze", d, det)
        if not sel:
            self._end_round(rd, "no_weakness")
        return det

    # ------------------------------------------------------------ 2) remedial（類題・品質監査・漏洩検査）
    def remedial(self):
        return self.run_stage("remedial", self._remedial)

    def _remedial(self):
        rd = self._require("remedial")
        cfg = self.state["config"]
        base = self._round_dir(rd["n"])
        mist = core.read_jsonl(os.path.join(base, "analyze", "mistakes.jsonl"))
        d = os.path.join(base, "remedial")
        os.makedirs(d)
        # 類題の元: 元の train ＋ 前の巡の類題（この巡の弱点がそこから出ることもある）。dev / eval は元のファイルを指す
        src = os.path.join(d, "src")
        os.makedirs(src)
        ds = self._full_dataset()
        prev = [r for p in self._remedial_files(rd["n"] - 1) for r in core.read_jsonl(p)]
        core.write_jsonl(os.path.join(src, "train.jsonl"), ds.get("train", []) + prev)
        for s in ("dev", "eval"):
            p = os.path.join(self.state["dataset"]["root"], f"{s}.jsonl")
            if os.path.exists(p):
                os.symlink(p, os.path.join(src, f"{s}.jsonl"))
        out = os.path.join(d, "rows")
        try:
            rows, man = make_remedial_balanced(src, mist, out, cfg["seed"], per_item=cfg["per_item"], round_=rd["n"])
        except ValueError as e:
            raise CycleHalt(f"類題を作れない: {e}") from e
        audit = self._audit_rows(rows, {r["id"] for r in mist}, ds, prev)
        atomic_write_json(os.path.join(d, "audit.json"), audit)
        if audit["errors"]:
            raise CycleHalt(f"類題の監査に失敗: {audit['errors'][:5]}")
        # 記録する出力: 類題（rows/ の全部）と監査。src/ の dev / eval は元を指す symlink なので記録しない
        # （中身は開くたびの dataset の照合で見ている）
        det = {"rows": len(rows), "pairs": len(rows) // 2, "sources": man["sources"], "warnings": len(audit["warnings"]),
               "by_template": man["by_template"]}
        self._finish_stage(rd, "remedial", out, det, extra_outputs=[os.path.join(d, "audit.json")])
        if not rows:
            self._end_round(rd, "no_remedial")
        return det

    def _audit_rows(self, rows, mistake_ids, ds, prev):
        """類題の品質監査と漏洩検査。errors が空なら合格。"""
        errors, warnings = [], []
        doms = set(self.state["domains"])
        for r in rows:
            if r.get("split") != "train":
                errors.append(f"{r['id']}: split が train でない（{r.get('split')}）")
            if r.get("label_source") != "rule" or r.get("source") not in (None, core.SOURCE):
                errors.append(f"{r['id']}: ルールの正解でない（label_source={r.get('label_source')}, source={r.get('source')}）")
            if r.get("target") is not None:
                errors.append(f"{r['id']}: 生成時に target（教師の確率）が入っている")
            if r.get("domain") not in doms:
                errors.append(f"{r['id']}: expert の分野でない（{r.get('domain')}）")
            if r.get("remedial_of") not in mistake_ids:
                errors.append(f"{r['id']}: 元の行 {r.get('remedial_of')} がこの巡の弱点の一覧にない")
            for p in r.get("images") or ():
                fp = core.resolve(p)
                if not os.path.exists(fp):
                    errors.append(f"{r['id']}: 画像がない {p}")
        tv = teacher_violations(rows)
        if tv:
            errors.append(f"Jev / Gemini Decision の出力らしき教師: {tv[:3]}")
        pk, _dev_ids, _eval_ids = self._protected()
        hits = pk.hits(rows)
        if hits:
            errors.append(f"dev / eval / 既存の評価セットとの重なり {len(hits)} 件: {hits[:5]}")
        # choice の正解位置の偏り（類題だけで「いつも同じ位置」の近道を作らない）
        pos = position_balance(rows)
        for k, v in pos.items():
            if v["n"] >= 4 * int(k) and v["max_dev"] > 0.2:
                errors.append(f"{k} 択の類題の正解位置が偏っている（{v['counts']}、最大のずれ {v['max_dev']:.2f}）")
        # 前の巡・元の train との内容の重なり
        old = {k for r in ds.get("train", []) + prev for k in r.get("content_keys", [])}
        dup = [r["id"] for r in rows if set(r.get("content_keys", [])) & old]
        if dup:
            errors.append(f"元の train / 前の巡の類題と内容が重なる {len(dup)} 件: {dup[:5]}")
        # ルールの正解の再計算・族の分離・対照ペア・偏り（公開した場所の画像で確かめ直す）
        rep = core.check_rows({"train": rows, **{s: ds[s] for s in ("dev", "eval") if s in ds}})
        errors += [f"check_rows: {e}" for e in rep["errors"][:20]]
        warnings += rep["warnings"]
        return {"rows": len(rows), "errors": errors, "warnings": warnings, "leak_hits": hits, "gold_position": pos,
                "existing_checked": (pk.existing or {}).get("sources"), "teacher_violations": tv}

    # ------------------------------------------------------------ 3) plan（書き出し・学習計画）
    def plan(self, compat=False):
        return self.run_stage("plan", self._plan, compat)

    def _plan(self, compat):
        from . import synth_score as sc

        rd = self._require("plan")
        cfg = self.state["config"]
        base = self._round_dir(rd["n"])
        d = os.path.join(base, "plan")
        os.makedirs(d)
        exp = os.path.join(d, "export")
        extra = self._remedial_files(rd["n"])
        bt = {"base_text": cfg["base_text"], "base_screens": cfg["base_screens"]} if cfg["with_base"] else {}
        # views/train には train.jsonl しかない → 書き出しに dev / eval は入らない
        man = sc.export(os.path.join(self.work, "views", "train"), exp, extra_train=extra, text_target=cfg["text_target"],
                        **bt)
        for n in ("screens_dev.jsonl", "dev_ja.jsonl", "screens_eval.jsonl", "text_eval.jsonl"):
            if core.read_jsonl(os.path.join(exp, n)):
                raise CycleHalt(f"書き出しの {n} が空でない（dev / eval を学習側に渡さない）")
        text = core.read_jsonl(os.path.join(exp, "text_train.jsonl"))
        scr = core.read_jsonl(os.path.join(exp, "screens_train.jsonl"))
        # 生成した行（類題を含む）は dev / eval と既存の評価セットの両方と、既存の教材（v2 / screens-v3 train）は
        # 生成した dev / eval とだけ照らす（既存の教材と既存の評価の重なりは学習側の --holdout で外れる）
        pk, _d, _e = self._protected()
        pk_gen, _d, _e = self._protected(with_existing=False)
        synth = [r for r in text + scr if r.get("label_source") == "rule" or r.get("source") == core.SOURCE]
        basers = [r for r in text + scr if not (r.get("label_source") == "rule" or r.get("source") == core.SOURCE)]
        hits = pk.hits(synth) + pk_gen.hits(basers)
        tv = teacher_violations(text + scr)
        bad_target = [r["id"] for r in text if r.get("source") == core.SOURCE and cfg["text_target"] != "none"
                      and r.get("target_kind") not in ("rule_soft", "gold_onehot")]
        exp_audit = {"text_train": len(text), "screens_train": len(scr), "leak_hits": hits, "teacher_violations": tv,
                     "bad_target_kind": bad_target[:20], "export_manifest": man["files"]}
        if hits or tv or bad_target:
            atomic_write_json(os.path.join(d, "export_audit.json"), exp_audit)
            raise CycleHalt(f"学習用の書き出しの監査に失敗（重なり {len(hits)}・教師 {len(tv)}・target {len(bad_target)}）")
        # 学習から外すための一覧（教材ではない）: 生成した dev / eval 全部と、既存の画像の評価セット
        ds = self._full_dataset()
        hold = os.path.join(d, "holdout")
        os.makedirs(hold)
        gen = ds.get("dev", []) + ds.get("eval", [])
        hold_text = os.path.join(hold, "holdout_text.jsonl")
        hold_scr = os.path.join(hold, "holdout_screens.jsonl")
        core.write_jsonl(hold_text, [r for r in gen if not r.get("images")])
        base_hold = core.read_jsonl(cfg["base_screens_holdout"]) if os.path.exists(cfg["base_screens_holdout"]) else []
        core.write_jsonl(hold_scr, base_hold + [r for r in gen if r.get("images")])
        run_name = f"ic-{self.state['name']}-{self.state['expert']}-r{rd['n']}"
        if len(run_name) > 80:
            raise CycleError(f"run 名が長すぎる: {run_name}")
        if os.path.exists(os.path.join(cfg["runs_root"], run_name)):
            raise CycleError(f"{os.path.join(cfg['runs_root'], run_name)} が既にある（別の name で init）")
        argv = [os.path.join(core.ROOT, ".venv-h2o", "bin", "python"), os.path.join(core.ROOT, "scripts", "train_h2o_student.py"),
                "--name", run_name, "--model", cfg["base_model"],
                "--train", os.path.join(exp, "text_train.jsonl"), "--licenses", os.path.join(exp, "licenses.json"),
                "--screens", os.path.join(exp, "screens_train.jsonl"),
                "--screens-dev", cfg["base_screens_dev"], "--dev-ja", cfg["base_dev_ja"],
                "--screens-holdout", hold_scr, "--holdout", ",".join(list(cfg["base_text_holdout"]) + [hold_text]),
                "--sources", cfg["sources"], "--seed", str(cfg["seed"])] + [str(x) for x in cfg["train_args"]]
        inputs = {}
        srcs = [os.path.join(exp, n) for n in sorted(os.listdir(exp))] + [hold_text, hold_scr, cfg["base_screens_dev"],
                                                                         cfg["base_dev_ja"], cfg["base_model"] + "/config.json"]
        srcs += list(cfg["base_text_holdout"]) + extra + ([cfg["base_text"], cfg["base_screens"]] if cfg["with_base"] else [])
        for p in srcs:
            if os.path.exists(p):
                inputs[p] = file_sha(p)
        code = {}
        for rel in TRAIN_CODE:
            fp = os.path.join(core.ROOT, rel)
            if os.path.exists(fp):
                code[rel] = file_sha(fp)
        plan = {"schema": SCHEMA, "expert": self.state["expert"], "round": rd["n"], "run_name": run_name,
                "argv": argv, "cwd": core.ROOT, "env": {"PYTHONDONTWRITEBYTECODE": "1"},
                "expected_adapter_dir": os.path.join(cfg["runs_root"], run_name, "best"),
                "seed": cfg["seed"], "inputs": dict(sorted(inputs.items())), "train_code_sha256": code,
                "synth_code_sha256": core.code_sha(), "dataset_sha256": self.state["dataset"]["sha256"],
                "incumbent": rd["incumbent"], "dev_for_best": [cfg["base_screens_dev"], cfg["base_dev_ja"]],
                "holdout_only": [hold_text, hold_scr],
                "note": "学習は GPU。ユーザーの了承（approve）の後でだけ実行する。生成した dev / eval は --holdout で外すだけ"}
        plan_sha = sha_bytes(canon(plan))
        atomic_write_json(os.path.join(d, "plan.json"), dict(plan, plan_sha256=plan_sha))
        with open(os.path.join(d, "plan.sh"), "w", encoding="utf-8") as f:
            f.write(f"# plan_sha256 {plan_sha}\n# 了承（approve）なしに実行しない。本番学習が止まっているときだけ。\n")
            f.write(f"cd {_q(core.ROOT)} && PYTHONDONTWRITEBYTECODE=1 " + " ".join(_q(x) for x in argv) + "\n")
        if compat:
            comp = sc.training_compat(exp, holdout=[r for p in cfg["base_text_holdout"] if os.path.exists(p)
                                                    for r in core.read_jsonl(p)] + core.read_jsonl(hold_text))
            exp_audit["training_compat"] = comp
        atomic_write_json(os.path.join(d, "export_audit.json"), exp_audit)
        det = {"plan_sha256": plan_sha, "run_name": run_name, "text_train": len(text), "screens_train": len(scr),
               "remedial_files": len(extra)}
        self._finish_stage(rd, "plan", d, det)
        return dict(det, plan=os.path.join(d, "plan.json"))

    def _load_plan(self, rd):
        p = os.path.join(self._round_dir(rd["n"]), "plan", "plan.json")
        plan = _load_json(p)
        sha = plan.pop("plan_sha256")
        if sha_bytes(canon(plan)) != sha or sha != rd["stages"]["plan"]["detail"]["plan_sha256"]:
            raise CycleHalt("plan.json の指紋が記録と違う")
        return plan, sha

    def _verify_plan_inputs(self, plan):
        for p, sha in plan["inputs"].items():
            if not os.path.exists(p) or file_sha(p) != sha:
                raise CycleHalt(f"学習計画の入力が計画のときと違う: {p}")
        for rel, sha in plan["train_code_sha256"].items():
            if file_sha(os.path.join(core.ROOT, rel)) != sha:
                raise CycleHalt(f"学習のコードが計画のときと違う: {rel}（plan をやり直して了承を取り直す）")

    # ------------------------------------------------------------ 4) approve（毎回ユーザーの了承）
    def approve(self, plan_sha, run_name, note=""):
        return self.run_stage("approve", self._approve, plan_sha, run_name, note)

    def _approve(self, plan_sha, run_name, note):
        rd = self._require("approve")
        plan, sha = self._load_plan(rd)
        if plan_sha != sha:
            raise CycleError(f"plan_sha256 が違う（今の計画は {sha}）。plan.json を読んで、その値を打ち込む")
        if run_name != plan["run_name"]:
            raise CycleError(f"run 名が違う（計画は {plan['run_name']}）")
        self._verify_plan_inputs(plan)
        d = os.path.join(self._round_dir(rd["n"]), "approve")
        os.makedirs(d)
        rec = {"plan_sha256": sha, "run_name": run_name, "approved_at": now(), "via": "cli", "note": note[:500],
               "single_use": True}
        atomic_write_json(os.path.join(d, "approval.json"), rec)
        self._finish_stage(rd, "approve", d, {"plan_sha256": sha, "run_name": run_name})
        return rec

    # ------------------------------------------------------------ 5) train（了承済みの計画だけ）
    def train(self, execute=False, runner=None, process_check=running_trainings):
        return self.run_stage("train", self._train, execute, runner, process_check)

    def _approved_plan(self, rd):
        plan, sha = self._load_plan(rd)
        ap = _load_json(os.path.join(self._round_dir(rd["n"]), "approve", "approval.json"))
        if ap.get("plan_sha256") != sha or ap.get("run_name") != plan["run_name"]:
            raise CycleHalt("了承の記録と計画が合わない")
        self._verify_plan_inputs(plan)
        return plan, sha, ap

    def _train(self, execute, runner, process_check):
        rd = self._require("train")
        plan, sha, ap = self._approved_plan(rd)
        if not execute:
            return {"dry_run": True, "plan_sha256": sha, "argv": plan["argv"]}
        if rd.get("train_started"):
            raise CycleError(f"round {rd['n']}: この了承での学習は既に始めた（{rd['train_started']}）。"
                             "結果は register で登録する。やり直すなら redo --stage approve で了承を取り直す")
        cfg = self.state["config"]
        if runner is None:
            if os.path.abspath(cfg["runs_root"]) != DEFAULT_RUNS_ROOT:
                raise CycleError("runs_root が既定と違うので、実際の学習は実行しない（試験用の設定）")
            runner = subprocess_runner
        others = process_check() if process_check else []
        if others:
            raise CycleError(f"train_h2o_student.py が動いている（{others[0]['pid']}）。本番学習に干渉しないよう、止まってから")
        if os.path.exists(os.path.join(cfg["runs_root"], plan["run_name"])):
            raise CycleError(f"{plan['run_name']} の run が既にある")
        rd["train_started"] = now()  # 了承は 1 回だけ使う（落ちても同じ了承で再実行しない）
        self._audit("train_start", rd["n"], "train", {"plan_sha256": sha, "run_name": plan["run_name"]})
        self._save()
        env = dict(os.environ, **plan["env"])
        log = os.path.join(self.work, f"train-r{rd['n']:03d}.log")
        rc = runner(plan["argv"], plan["cwd"], env, log)
        self._audit("train_exit", rd["n"], "train", {"returncode": rc})
        self._save()
        if rc != 0:
            raise CycleHalt(f"学習が終了コード {rc} で終わった（{log}）")
        return self._register(rd, plan["expected_adapter_dir"])

    def register(self, adapter_dir=None):
        return self.run_stage("train", self._register_cmd, adapter_dir)

    def _register_cmd(self, adapter_dir):
        rd = self._require("train")
        plan, _sha, _ap = self._approved_plan(rd)
        return self._register(rd, adapter_dir or plan["expected_adapter_dir"])

    def _register(self, rd, adapter_dir):
        plan, sha, ap = self._approved_plan(rd)
        ad = os.path.abspath(adapter_dir)
        if ad != os.path.abspath(plan["expected_adapter_dir"]):
            raise CycleHalt(f"adapter の場所が計画と違う: {ad}（計画 {plan['expected_adapter_dir']}）")
        st = os.path.join(ad, "adapters.safetensors")
        for f in ("adapters.safetensors", "adapter_config.json"):
            if not os.path.exists(os.path.join(ad, f)):
                raise CycleHalt(f"adapter に {f} がない: {ad}（best が作られなかった？）")
        t_ap = _dt.datetime.fromisoformat(ap["approved_at"]).timestamp()
        if os.path.getmtime(st) + 1 < t_ap:
            raise CycleHalt("adapter が了承より前に作られている（この計画の学習の結果でない）")
        # train_h2o_student.py の save は best/adapter_config.json に step と run_config（引数）を書く
        prog = _load_json(os.path.join(ad, "adapter_config.json"))
        rc = prog.get("run_config") or {}
        want = _argv_dict(plan["argv"])
        diffs = []
        bm = os.path.relpath(os.path.abspath(self.state["config"]["base_model"]), core.ROOT)
        if prog.get("base_model_dir") not in (bm, os.path.abspath(self.state["config"]["base_model"])):
            diffs.append(f"base_model_dir: {prog.get('base_model_dir')!r} ≠ {bm!r}")
        for flag, key in (("--name", "name"), ("--model", "model"), ("--train", "train"), ("--screens", "screens"),
                          ("--licenses", "licenses"),
                          ("--screens-dev", "screens_dev"), ("--dev-ja", "dev_ja"), ("--holdout", "holdout"),
                          ("--screens-holdout", "screens_holdout"), ("--sources", "sources"), ("--seed", "seed")):
            if str(rc.get(key)) != str(want.get(flag)):
                diffs.append(f"{key}: {rc.get(key)!r} ≠ {want.get(flag)!r}")
        if diffs:
            raise CycleHalt(f"adapter の run_config が計画と違う: {diffs[:4]}")
        self._router_check(ad)
        asha, csha = file_sha(st), file_sha(os.path.join(ad, "adapter_config.json"))
        d = os.path.join(self._round_dir(rd["n"]), "train")
        os.makedirs(d)
        rec = {"adapter_dir": ad, "adapter_sha256": asha, "adapter_config_sha256": csha, "plan_sha256": sha,
               "step": prog.get("step"),
               "registered": now(), "adapter_mtime": os.path.getmtime(st)}
        atomic_write_json(os.path.join(d, "adapter.json"), rec)
        self._finish_stage(rd, "train", d, {"adapter_dir": ad, "adapter_sha256": asha, "adapter_config_sha256": csha,
                                            "step": prog.get("step")})
        return rec

    def _router_check(self, adapter_dir):
        """ルーターの submit と同じ検査（設定・safetensors の見出し・基盤の版）。読むだけで、登録簿には触らない。"""
        try:
            cfg, _sha = router.load_adapter_config(os.path.join(adapter_dir, router.CONFIG_FILE))
            router.check_adapter(os.path.join(adapter_dir, router.ADAPTER_FILE), cfg,
                                 router.base_identity(self.state["base_model"]["dir"]))
        except router.RouterError as e:
            raise CycleHalt(f"adapter がルーターの検査を通らない: {e}") from e

    @staticmethod
    def _verify_registered(reg):
        for name, key in (("adapters.safetensors", "adapter_sha256"), ("adapter_config.json", "adapter_config_sha256")):
            p = os.path.join(reg["adapter_dir"], name)
            if not os.path.exists(p) or file_sha(p) != reg[key]:
                raise CycleHalt(f"登録した adapter が変わっている: {p}")

    # ------------------------------------------------------------ 6) evaluate（dev で基準と比べる）
    def evaluate(self, cand_pred, base_pred=None):
        return self.run_stage("evaluate", self._evaluate, cand_pred, base_pred)

    def _load_dev_pred(self, what, path, dev, model, eval_ids):
        """dev の予測を受け取る: 記録どおり・このモデル・この dev の全行・予測の欠けなし。戻り (manifest, pred_rows)。"""
        man, rows = self._load_pred(path, what)
        ev = sorted({str(r["id"]) for r in rows} & eval_ids)
        if ev:
            raise CycleHalt(f"{what}の予測に eval（最終評価）の予測が {len(ev)} 件ある。最終評価は判断に使わない")
        self._match_pred(what, man, rows, dev, model, forbid_ids=eval_ids)
        skipped = sorted(str(r["id"]) for r in rows if "p" not in r)
        if skipped:
            raise CycleError(f"{what}の dev 予測が {len(skipped)}/{len(dev)} 件欠けている（飛ばした行。例 {skipped[:3]}）")
        return man, rows

    def _evaluate(self, cand_pred, base_pred):
        rd = self._require("evaluate")
        cfg = self.state["config"]
        reg = _load_json(os.path.join(self._round_dir(rd["n"]), "train", "adapter.json"))
        self._verify_registered(reg)
        _train, dev = self._views()
        inc = self.state["incumbent"]
        if base_pred is None:
            ref = inc.get("dev_pred")
            if not ref:
                raise CycleError(f"基準 {inc['label']} の dev 予測が要る（--base-pred）")
            base_pred = os.path.join(self.work, ref["path"])
            if not os.path.exists(base_pred) or file_sha(base_pred) != ref["sha256"]:
                raise CycleHalt("基準の dev 予測が記録と違う")
        _pk, _all_dev, eval_ids = self._protected(with_existing=False)
        model = {"kind": "adapter", **{k: reg[k] for k in ("adapter_dir", "adapter_sha256", "adapter_config_sha256")}}
        bman, brows = self._load_dev_pred("基準の ", base_pred, dev, inc, eval_ids)
        cman, crows = self._load_dev_pred("候補の ", cand_pred, dev, model, eval_ids)
        diff = prov.same_inference(bman, cman)
        if diff:
            raise CycleError(f"基準と候補で推論の条件が違う: {diff}（同じ条件で予測し直し、--base-pred でも渡す）")
        dp = prov.same_prompts(brows, crows)
        if dp:
            raise CycleError(f"基準と候補でモデルに渡した入力が違う行が {len(dp)} 件（例 {dp[:3]}）")
        res = compare(dev, _as_preds(brows), _as_preds(crows), cfg)
        sim = bool(self.state["simulation"])
        verdict = res["verdict"]
        status = "simulated_candidate" if verdict == "candidate" and sim else verdict
        cand = {"schema_version": CANDIDATE_SCHEMA_VERSION, "expert": self.state["expert"],
                "adapter_dir": reg["adapter_dir"], "adapter_sha256": reg["adapter_sha256"], "status": "candidate"}
        if verdict == "candidate":
            # 候補を書く前に、形と adapter をルーターの検査でもう一度確かめる
            self._router_check(reg["adapter_dir"])
            validate_candidate(cand)
            router.validate_candidate(cand)
        d = os.path.join(self._round_dir(rd["n"]), "evaluate")
        os.makedirs(d)
        bp, cp = os.path.join(d, "pred_dev_base.jsonl"), os.path.join(d, "pred_dev_candidate.jsonl")
        self._copy_pred(base_pred, bp, bman)
        self._copy_pred(cand_pred, cp, cman)
        pv = lambda m: {"pred_sha256": m["output"]["sha256"], "manifest_sha256": m["manifest_sha256"],  # noqa: E731
                        "model_sha256": m["model"]["sha256"], "adapter": m["adapter"], "simulated": m["simulated"]}
        res.update({"round": rd["n"], "status": status, "simulation": sim, "base": inc["label"],
                    "candidate": reg["adapter_dir"], "candidate_sha256": reg["adapter_sha256"],
                    "provenance": {"base": pv(bman), "candidate": pv(cman), "inference": cman["inference"]}})
        atomic_write_json(os.path.join(d, "evaluation.json"), res)
        out = None
        if verdict == "candidate":
            self._verify_registered(reg)  # 書く直前にもう一度
            out = os.path.join(d, "simulated_candidate.json" if sim else "candidate.json")
            atomic_write_json(out, {"simulated": True, "candidate": cand} if sim else cand)
        elif verdict == "held":
            out = os.path.join(d, "hold.json")
            atomic_write_json(out, {"status": "held", "expert": self.state["expert"], "adapter_dir": reg["adapter_dir"],
                                    "adapter_sha256": reg["adapter_sha256"], "reasons": res["hold"],
                                    "evidence": res["evidence"], "simulation": sim})
        self._finish_stage(rd, "evaluate", d, {k: res[k] for k in ("verdict", "status", "failed", "hold", "delta")})
        if verdict == "candidate":
            self.state["incumbent"] = dict(model, label="adapter:" + reg["adapter_dir"], round=rd["n"],
                                           dev_pred=self._pred_ref(cp, cman))
        else:
            inc["dev_pred"] = self._pred_ref(bp, bman)
        self._end_round(rd, status, {"file": os.path.relpath(out, self.work) if out else None, "failed": res["failed"],
                                     "hold": res["hold"]})
        return res

    def _set_incumbent_dev_pred(self, path, dev):
        eval_ids = {r["id"] for r in self._full_dataset().get("eval", [])}
        man, _rows = self._load_dev_pred("基準の ", path, dev, self.state["incumbent"], eval_ids)
        dst = os.path.join(self.work, "baseline_pred_dev.jsonl")
        self._copy_pred(path, dst, man)
        self.state["incumbent"]["dev_pred"] = self._pred_ref(dst, man)
        self._audit("baseline_dev_pred", detail={"sha256": man["output"]["sha256"], "manifest_sha256": man["manifest_sha256"],
                                                 "n": len(dev)})

    # ------------------------------------------------------------ やり直し・状態
    def redo(self, stage, note):
        if stage not in STAGES:
            raise CycleError(f"stage は {', '.join(STAGES)}")
        if not note:
            raise CycleError("redo には理由（--note）が要る")
        rd = self._current_round()
        if rd is None or rd.get("status") in TERMINAL:
            raise CycleError("進行中の round がない（終わった round はやり直さない。次の round で）")
        if stage == "analyze":
            raise CycleError("analyze はやり直さない（予測を変えるなら、この round を redo --stage remedial ではなく新しい cycle で）")
        moved = []
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for s in STAGES[STAGES.index(stage):]:
            if s in rd["stages"]:
                del rd["stages"][s]
            dd = os.path.join(self._round_dir(rd["n"]), s)
            if os.path.isdir(dd):
                os.rename(dd, f"{dd}.redo-{stamp}")
                moved.append(s)
        if STAGES.index(stage) <= STAGES.index("approve"):
            rd.pop("train_started", None)
        self._audit("redo", rd["n"], stage, {"note": note, "moved": moved})
        self._save()
        return moved

    def next_step(self) -> dict:
        st = self.state
        if st.get("halted"):
            return {"stage": "halted", "hint": "原因を確かめてから clear-halt --note ..."}
        rd = self._current_round()
        if rd is None or rd.get("status") in TERMINAL:
            if len(st["rounds"]) >= st["config"]["max_rounds"]:
                return {"stage": "done", "hint": "max_rounds に達した"}
            return {"stage": "analyze", "hint": "基準のモデルで train の予測を作り（GPU・ユーザーが実行）、analyze --pred で渡す",
                    "predict_command": self.predict_command("train", n=len(st["rounds"]) + 1)}
        for s in STAGES:
            if s not in rd["stages"]:
                h = {"stage": s, "round": rd["n"]}
                if s == "analyze":
                    h["hint"] = "基準のモデルで train の予測を作り（GPU・ユーザーが実行）、analyze --pred で渡す"
                    h["predict_command"] = self.predict_command("train", n=rd["n"])
                elif s == "remedial":
                    h["hint"] = "remedial（類題・品質監査・漏洩検査。CPU）"
                elif s == "plan":
                    h["hint"] = "plan（学習用の書き出しと学習計画。CPU）"
                elif s == "approve":
                    plan, sha = self._load_plan(rd)
                    h["hint"] = f"plan.json を確かめてから approve --plan-sha {sha} --run-name {plan['run_name']}"
                elif s == "train":
                    h["hint"] = ("train --execute（本番学習が止まっているとき）か、plan.sh を手で回して register"
                                 + ("（学習は開始済み。register で登録）" if rd.get("train_started") else ""))
                elif s == "evaluate":
                    h["hint"] = "候補の adapter で dev の予測を作り（GPU・ユーザーが実行）、evaluate --cand-pred で渡す"
                    reg = _load_json(os.path.join(self._round_dir(rd["n"]), "train", "adapter.json"))
                    h["predict_command"] = self.predict_command("dev", reg["adapter_dir"], n=rd["n"])
                    if not st["incumbent"].get("dev_pred"):
                        h["base_predict_command"] = self.predict_command("dev", st["incumbent"].get("adapter_dir"), n=rd["n"],
                                                                         tag="base")
                return h
        return {"stage": "?"}

    def predict_command(self, split, adapter_dir=None, *, n, tag=None):
        """予測（GPU）のコマンド。cycle は実行しない。"""
        if split == "train":
            data, adapter_dir = os.path.join(self.work, "views", "train"), self.state["incumbent"].get("adapter_dir")
        else:
            data = os.path.join(self.work, "views", "dev")
        tag = tag or ("base" if split == "train" else "cand")
        out = os.path.join(self.work, f"pred-{split}-r{n:03d}-{tag}.jsonl")
        cmd = [".venv-h2o/bin/python", "scripts/predict_lora_synth.py", "--data", data, "--splits", split,
               "--model", self.state["base_model"]["dir"], "--max-tokens", str(self.state["config"]["max_tokens"])]
        if split == "train":
            for p in self._remedial_files(n - 1):
                cmd += ["--extra", p]
        if adapter_dir:
            cmd += ["--adapter", adapter_dir]
        return " ".join(_q(x) for x in cmd + ["--out", out])

    def summary(self) -> dict:
        st = self.state
        return {"work": self.work, "name": st["name"], "expert": st["expert"], "domains": st["domains"],
                "halted": st["halted"], "incumbent": {k: v for k, v in st["incumbent"].items() if k != "dev_pred"},
                "rounds": [{"n": r["n"], "status": r.get("status"), "stages": list(r["stages"])} for r in st["rounds"]],
                "simulation": st["simulation"],
                "candidates": [os.path.join(self._round_dir(r["n"]), "evaluate", "candidate.json")
                               for r in st["rounds"] if r.get("status") == "candidate"],
                "held": [os.path.join(self._round_dir(r["n"]), "evaluate", "hold.json")
                         for r in st["rounds"] if r.get("status") == "held"],
                "audit_entries": st["audit_n"], "next": self.next_step()}


# ---------------------------------------------------------------- 類題（正解位置を回す版）
def position_balance(rows) -> dict:
    """choice の行の正解位置の分布（選択肢の数ごと）。"""
    cnt = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r.get("type") == "choice":
            cnt[len(r["gold"])][r["gold"].index(1.0)] += 1
    out = {}
    for k, c in sorted(cnt.items()):
        n = sum(c.values())
        out[str(k)] = {"n": n, "counts": [c.get(i, 0) for i in range(k)],
                       "max_dev": max(abs(c.get(i, 0) / n - 1 / k) for i in range(k))}
    return out


def make_remedial_balanced(dataset_root, mist, out_root, seed, *, per_item=2, round_=1):
    """synth_score.make_remedial と同じ規則（train の行だけ・同じひな形・族・構造・新しい名前と数字・既存の全分割と
    内容が重ならない・dev / eval の族の鍵を使わない）で類題を作る。違い: ひな形ごとに 1 つの PairBuilder を使い、
    choice の正解位置を組ごとに回す（make_remedial は元の行ごとに PairBuilder を作り直し、位置の数を進めないので、
    類題の 1 問目の正解がいつも先頭になる）。乱数の名前空間も分ける（"improvement_cycle"）。"""
    from .synth_score import _fam_tuple

    by_split = core.load_dataset(dataset_root)
    rows_by_id = {r["id"]: r for v in by_split.values() for r in v}
    bad = [m["id"] for m in mist if rows_by_id.get(m["id"], {}).get("split") != "train"]
    if bad:
        raise ValueError(f"train 以外の行（または不明な id）から類題は作らない: {bad[:5]}")
    core.load_templates(sorted({rows_by_id[m["id"]]["domain"] for m in mist}) or core.DOMAINS)
    used = {k for v in by_split.values() for r in v for k in r.get("content_keys", [])}
    blocked = {k for s in ("eval", "dev") for r in by_split.get(s, []) for k in r.get("family_keys", [])}
    out_root = os.path.abspath(out_root)
    if os.path.exists(out_root):
        raise ValueError(f"{out_root} が既にある")
    parent = os.path.dirname(out_root)
    stage = os.path.join(parent, f".{os.path.basename(out_root)}.staging-{os.getpid()}")
    os.makedirs(stage)
    try:
        srcs, seen = [], set()
        for m in mist:
            src = rows_by_id[m["id"]]
            if src["pair_id"] not in seen:
                seen.add(src["pair_id"])
                srcs.append((src, m.get("reason")))
        builders, new_rows, exhausted = {}, [], 0
        for src, reason in srcs:
            t = core.TEMPLATES[src["template"]]
            fam = _fam_tuple(t, src["family"])
            pb = builders.get(t.name) or builders.setdefault(t.name, core.PairBuilder(t, "train", seed, stage, out_root))
            force = dict(src["rule"].get("structure") or {})
            for j in range(per_item):
                pid = f"{src['pair_id']}-c{round_}-{j}"
                rng = core.rng_for(seed, "improvement_cycle", round_, src["pair_id"], j)
                got = None
                for _ in range(core.MAX_ATTEMPTS):
                    res = pb.build(rng, fam, pid, 0, force=force, fonts=core.FONTS_TRAIN)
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
                    continue
                rs, ck, canv = got
                pb.pos_counter[len(core.option_keys_of(rs[0]))] += 1
                pb.save(rs, canv)
                used |= ck
                for r in rs:
                    r.update(remedial_of=src["id"], remedial_reason=reason, remedial_round=round_)
                new_rows += rs
        new_rows.sort(key=lambda r: r["id"])
        core.write_jsonl(os.path.join(stage, "train.jsonl"), new_rows)
        rep = core.check_rows({"train": new_rows, **{s: by_split[s] for s in ("eval", "dev") if s in by_split}},
                              image_root=stage, published_root=out_root)
        if rep["errors"]:
            raise ValueError(f"類題の検査に失敗: {rep['errors'][:5]}")
        man = {"version": core.VERSION, "kind": "remedial", "generator": "improvement_cycle.make_remedial_balanced",
               "round": round_, "seed": seed, "per_item": per_item, "sources": len(srcs), "rows": len(new_rows),
               "pairs": len(new_rows) // 2, "exhausted": exhausted, "by_reason": _count(m.get("reason") for m in mist),
               "by_template": _count(r["template"] for r in new_rows),
               "jsonl_sha256": core.file_sha256(os.path.join(stage, "train.jsonl")), "code_sha256": core.code_sha(),
               "dataset": os.path.abspath(dataset_root), "checks": {"errors": 0, "warnings": len(rep["warnings"])}}
        atomic_write_json(os.path.join(stage, "manifest.json"), man)
        os.rename(stage, out_root)
        return new_rows, man
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


# ---------------------------------------------------------------- 比較
def _as_preds(pred_rows) -> dict:
    """照合済みの予測の行 → 採点の入力（synth_score.load_predictions と同じ形）。ファイルを読み直さない。"""
    return {str(r["id"]): {"p": [float(x) for x in r["p"]]} for r in pred_rows if "p" in r}


def family_evidence(dev, base_correct, cand_correct, cfg) -> tuple:
    """改善の根拠を独立な族で見る。*_correct は行 id → 正誤。戻り (evidence, 保留の理由)。"""
    unit = independent_units(dev)
    diff, templates = defaultdict(int), defaultdict(set)
    for r in dev:
        g = int(cand_correct[r["id"]]) - int(base_correct[r["id"]])
        diff[unit[r["id"]]] += g
        if g > 0:
            templates[unit[r["id"]]].add(r["template"])
    up = sorted(u for u, x in diff.items() if x > 0)
    down = sorted(u for u, x in diff.items() if x < 0)
    tpl = sorted({t for u in up for t in templates[u]})
    ev = {"families": len(diff), "improved": len(up), "worsened": len(down), "net": len(up) - len(down),
          "p_value": signflip_p(diff.values()), "test": "sign-flip exact, one-sided, per independent family",
          "improved_templates": tpl, "improved_families": up, "worsened_families": down}
    hold = []
    if ev["families"] < cfg["min_dev_families"]:
        hold.append(f"dev の独立な族が {ev['families']} しかない（min_dev_families {cfg['min_dev_families']}）")
    if ev["net"] < cfg["min_gain_families"]:
        hold.append(f"改善した族 − 悪化した族が {len(up)} − {len(down)} = {ev['net']}（min_gain_families {cfg['min_gain_families']}）")
    if not ev["p_value"] < cfg["family_alpha"]:
        hold.append(f"族ごとの検定の p={ev['p_value']:.4f} が family_alpha {cfg['family_alpha']} 未満でない")
    if len(tpl) < cfg["min_gain_templates"]:
        hold.append(f"改善した族のひな形が {len(tpl)} 種類だけ（min_gain_templates {cfg['min_gain_templates']}）: {tpl}")
    return ev, hold


def _rows_scored(rows, preds, overconf):
    from . import synth_score as sc

    rep, per = sc.score({"dev": rows}, preds, overconf=overconf)
    return rep["dev"], {r["id"]: r for r in per}


def compare(dev, base_preds, cand_preds, cfg) -> dict:
    """dev で基準と候補を比べる。戻り: 指標・差・退行・反転・根拠と判定。

    verdict: failed（退行・改善なし）があれば rejected、無くて hold（根拠の不足）があれば held、どちらも無ければ candidate。"""
    rb, pb = _rows_scored(dev, base_preds, cfg["overconf"])
    rc, pc = _rows_scored(dev, cand_preds, cfg["overconf"])
    failed, hold = [], []
    if rb["missing"] or rc["missing"]:
        failed.append(f"dev の予測の欠け（基準 {rb['missing']}・候補 {rc['missing']}）")
    mean_pg = lambda per: (sum(r.get("p_gold", 0.0) for r in per.values()) / len(per)) if per else None  # noqa: E731
    keys = ("acc", "pair_acc", "nll", "brier", "ece", "overconfident")
    base_m = {k: rb.get(k) for k in keys}
    cand_m = {k: rc.get(k) for k in keys}
    base_m["p_gold"], cand_m["p_gold"] = mean_pg(pb), mean_pg(pc)
    delta = {k: (cand_m[k] - base_m[k]) if isinstance(cand_m[k], (int, float)) and isinstance(base_m[k], (int, float))
             else None for k in cand_m}
    if not failed:
        if delta["acc"] is None or delta["acc"] <= 0:
            failed.append(f"正答率が上がっていない（{delta['acc']}）")
        elif delta["acc"] < cfg["min_acc_gain"] - 1e-12:
            hold.append(f"正答率の向上 {delta['acc']:+.4f} が min_acc_gain {cfg['min_acc_gain']} に届かない")
        if delta["pair_acc"] is not None and delta["pair_acc"] < -cfg["pair_tol"] - 1e-12:
            failed.append(f"ペア正答率が {delta['pair_acc']:+.4f} 下がった")
        for k, tol in (("nll", cfg["nll_tol"]), ("brier", cfg["brier_tol"]), ("ece", cfg["ece_tol"])):
            if delta[k] is not None and delta[k] > tol + 1e-12:
                failed.append(f"{k} が {delta[k]:+.4f} 悪化（許容 {tol}）")
    groups = []
    for key in ("by_domain", "by_template", "by_tag"):
        for g, b in rb.get(key, {}).items():
            c = rc.get(key, {}).get(g)
            if not c:
                continue
            item = {"kind": key[3:], "group": g, "n": b["n"], "base_acc": b["acc"], "cand_acc": c["acc"],
                    "delta": c["acc"] - b["acc"], "base_pair_acc": b.get("pair_acc"), "cand_pair_acc": c.get("pair_acc")}
            item["regressed"] = b["n"] >= cfg["min_group_n"] and item["delta"] < -cfg["group_tol"] - 1e-12
            groups.append(item)
            if item["regressed"] and not rb["missing"] and not rc["missing"]:
                failed.append(f"{item['kind']} {g}（n={b['n']}）の正答率が {item['delta']:+.3f} 下がった")
    lost = sorted(i for i in pb if pb[i]["correct"] and not pc[i]["correct"])
    gained = sorted(i for i in pb if not pb[i]["correct"] and pc[i]["correct"])
    n = len(dev)
    if n and len(lost) > cfg["max_lost_ratio"] * n + 1e-12:
        failed.append(f"基準で正解・候補で誤答が {len(lost)}/{n} 行（上限 {cfg['max_lost_ratio']}）")
    pairs = defaultdict(list)
    for r in dev:
        pairs[r["pair_id"]].append(r["id"])
    full = {p: ids for p, ids in pairs.items() if len(ids) == 2}
    lost_pairs = sorted(p for p, ids in full.items()
                        if all(pb[i]["correct"] for i in ids) and not all(pc[i]["correct"] for i in ids))
    if full and len(lost_pairs) > cfg["max_lost_pair_ratio"] * len(full) + 1e-12:
        failed.append(f"基準で両方正解・候補で崩れたペアが {len(lost_pairs)}/{len(full)} 組")
    p = mcnemar_p(len(lost), len(gained))
    if cfg.get("mcnemar_alpha") is not None and not p < cfg["mcnemar_alpha"]:
        hold.append(f"McNemar p={p:.4f} が alpha {cfg['mcnemar_alpha']} 未満でない")
    evidence, more = family_evidence(dev, {i: r["correct"] for i, r in pb.items()}, {i: r["correct"] for i, r in pc.items()}, cfg)
    hold += more
    verdict = "rejected" if failed else "held" if hold else "candidate"
    return {"n": n, "pairs": len(full), "base": base_m, "cand": cand_m, "delta": delta, "groups": groups,
            "lost": lost, "gained": gained, "lost_pairs": lost_pairs, "mcnemar_p": p, "evidence": evidence,
            "criteria": {k: cfg[k] for k in ("min_acc_gain", "min_dev_families", "min_gain_families", "family_alpha",
                                             "min_gain_templates", "pair_tol", "nll_tol", "brier_tol", "ece_tol", "group_tol",
                                             "min_group_n", "max_lost_ratio", "max_lost_pair_ratio", "mcnemar_alpha")},
            "failed": failed, "hold": hold, "verdict": verdict}


def validate_candidate(c: dict):
    """ルーター向けの候補 JSON の形を確かめる（余計な鍵も許さない）。"""
    want = {"schema_version", "expert", "adapter_dir", "adapter_sha256", "status"}
    if set(c) != want:
        raise ValueError(f"候補の鍵が違う: {sorted(c)}")
    if c["schema_version"] != CANDIDATE_SCHEMA_VERSION or c["status"] != "candidate":
        raise ValueError("schema_version / status が違う")
    if c["expert"] not in EXPERTS:
        raise ValueError(f"expert が違う: {c['expert']}")
    d = c["adapter_dir"]
    if not isinstance(d, str) or not os.path.isabs(d) or ".." in d.split(os.sep) or os.path.normpath(d) != d.rstrip(os.sep):
        raise ValueError("adapter_dir は正規化された絶対パス")
    if not re.fullmatch(r"[0-9a-f]{64}", c["adapter_sha256"]):
        raise ValueError("adapter_sha256 は 64 桁の 16 進")
    return True


# ---------------------------------------------------------------- 補助
def _dataset_fingerprint(root):
    root = os.path.abspath(root)
    files = {}
    for n in ("train.jsonl", "dev.jsonl", "eval.jsonl", "manifest.json", "eval_lock.json"):
        p = os.path.join(root, n)
        if not os.path.exists(p):
            raise CycleError(f"データセットに {n} がない: {root}")
        files[n] = file_sha(p)
    man = _load_json(os.path.join(root, "manifest.json"))
    for s in ("train", "dev", "eval"):
        if (man.get("jsonl_sha256") or {}).get(s) not in (None, files[f"{s}.jsonl"]):
            raise CycleError(f"データセットの {s}.jsonl が manifest の sha256 と違う")
    return {"root": root, "sha256": files}


def _code_shas():
    out = {"synth": core.code_sha()}
    for rel in ("jevdistill/improvement_cycle.py", "jevdistill/pred_provenance.py", "jevdistill/expert_router.py",
                "jevdistill/synth_score.py"):
        fp = os.path.join(core.ROOT, rel)
        if os.path.exists(fp):
            out[rel] = file_sha(fp)
    return out


def _check_train_args(args):
    if not isinstance(args, (list, tuple)):
        raise CycleError("train_args は引数のリスト")
    for x in args:
        flag = str(x).split("=", 1)[0]
        if flag in RESERVED_TRAIN_FLAGS:
            raise CycleError(f"{flag} は cycle が決める（train_args に入れない）")


def _argv_dict(argv):
    out = {}
    i = 0
    while i < len(argv):
        if argv[i].startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            out[argv[i]] = argv[i + 1]
            i += 2
        else:
            i += 1
    return out


def _weakness(per, mist):
    by = defaultdict(lambda: {"n": 0, "wrong": 0, "overconfident": 0, "conf_wrong": []})
    for r in per:
        b = by[r["row"]["template"]]
        b["n"] += 1
    for m in mist:
        b = by[m["template"]]
        b["wrong"] += 1
        b["overconfident"] += m["reason"] == "overconfident"
        if m.get("conf") is not None:
            b["conf_wrong"].append(m["conf"])
    out = []
    for t, b in by.items():
        cw = b.pop("conf_wrong")
        out.append(dict(b, template=t, err_rate=b["wrong"] / b["n"] if b["n"] else 0.0,
                        mean_conf_wrong=sum(cw) / len(cw) if cw else None))
    out.sort(key=lambda x: (-x["err_rate"], -x["overconfident"], x["template"]))
    return out


def _select(mist, max_sources, max_per_template):
    """過信 → 正解の確率が低い順。ひな形ごとの上限と全体の上限。決定的。"""
    order = sorted(mist, key=lambda m: (m["reason"] != "overconfident", m.get("p_gold") if m.get("p_gold") is not None else 0.0,
                                        m["id"]))
    per_t, out = defaultdict(int), []
    for m in order:
        if max_per_template and per_t[m["template"]] >= max_per_template:
            continue
        if max_sources and len(out) >= max_sources:
            break
        per_t[m["template"]] += 1
        out.append(m)
    return out


def _count(xs):
    out = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return dict(sorted(out.items()))


def _q(s):
    s = str(s)
    return s if re.fullmatch(r"[A-Za-z0-9_./=,:+-]+", s) else "'" + s.replace("'", "'\\''") + "'"
