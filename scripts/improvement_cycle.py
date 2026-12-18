"""専門 LoRA（image / operation / ja）の自動改善サイクルの CLI。手順・判定・制約は IMPROVEMENT_CYCLE.md。

CPU だけで動く（予測と学習は GPU なので、このコマンドは「何を回すか」を出すだけ。学習は approve の後に
train --execute を付けたときだけ実行する）。ネットワークに出ない。既定で nice 10 で動く（本番学習の邪魔をしない）。

  W=data/improvement_cycle/ja-c1
  .venv-h2o/bin/python scripts/improvement_cycle.py init --work $W --dataset data/lora-synth/v1-small --expert ja
  .venv-h2o/bin/python scripts/improvement_cycle.py status --work $W            # 次にすること（予測のコマンドも出す）
  .venv-h2o/bin/python scripts/improvement_cycle.py analyze --work $W --pred <基準の train 予測>.jsonl
  .venv-h2o/bin/python scripts/improvement_cycle.py remedial --work $W
  .venv-h2o/bin/python scripts/improvement_cycle.py plan --work $W [--compat]
  .venv-h2o/bin/python scripts/improvement_cycle.py approve --work $W --plan-sha <plan.json の plan_sha256> --run-name <run 名>
  .venv-h2o/bin/python scripts/improvement_cycle.py train --work $W [--execute]  # --execute なしは表示だけ
  .venv-h2o/bin/python scripts/improvement_cycle.py register --work $W           # plan.sh を手で回したとき
  .venv-h2o/bin/python scripts/improvement_cycle.py evaluate --work $W --cand-pred <候補の dev 予測> [--base-pred <基準の dev 予測>]
  .venv-h2o/bin/python scripts/improvement_cycle.py verify --work $W
  .venv-h2o/bin/python scripts/improvement_cycle.py redo --work $W --stage plan --note "理由"
  .venv-h2o/bin/python scripts/improvement_cycle.py clear-halt --work $W --note "原因と対処"

終了コード: 0 成功 / 2 使い方・前提の誤り（状態は変えない） / 3 異常で停止（halted に記録。clear-halt まで止まる）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from jevdistill import improvement_cycle as ic  # noqa: E402


def _print(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def _parse_config(a) -> dict:
    cfg = {}
    for kv in a.set or ():
        if "=" not in kv:
            raise ic.CycleError(f"--set は 鍵=値: {kv}")
        k, v = kv.split("=", 1)
        if k not in ic.DEFAULTS:
            raise ic.CycleError(f"知らない設定: {k}（{', '.join(ic.DEFAULTS)}）")
        d = ic.DEFAULTS[k]
        if isinstance(d, bool):
            cfg[k] = v.lower() in ("1", "true", "yes", "on")
        elif isinstance(d, int) and not isinstance(d, bool):
            cfg[k] = int(v)
        elif isinstance(d, float) or d is None:
            cfg[k] = None if v.lower() in ("none", "") else float(v)
        elif isinstance(d, list):
            cfg[k] = [x for x in v.split(",") if x] if v else []
        else:
            cfg[k] = v
    if a.train_arg:
        cfg["train_args"] = list(a.train_arg)
    return cfg


def cmd_init(a):
    c = ic.Cycle.init(a.work, a.dataset, a.expert, name=a.name,
                      domains=[d for d in a.domains.split(",") if d] if a.domains else None,
                      baseline_adapter=a.baseline_adapter, baseline_dev_pred=a.baseline_dev_pred, config=_parse_config(a))
    c.open()
    try:
        _print(c.summary())
    finally:
        c.close()


def _with(a, fn, allow_halted=False):
    c = ic.Cycle(a.work).open(allow_halted=allow_halted)
    try:
        return fn(c)
    finally:
        c.close()


def cmd_status(a):
    _with(a, lambda c: _print(c.summary()), allow_halted=True)


def cmd_verify(a):
    def go(c):
        n = c.verify_audit()
        if not c.state.get("halted"):
            c._verify_inputs()
        _print({"ok": True, "audit_entries": n, "halted": c.state.get("halted")})
    _with(a, go, allow_halted=True)


def cmd_analyze(a):
    _with(a, lambda c: _print(c.analyze(a.pred, model_label=a.model_label)))


def cmd_remedial(a):
    _with(a, lambda c: _print(c.remedial()))


def cmd_plan(a):
    def go(c):
        res = c.plan(compat=a.compat)
        _print(res)
        print(f"\n計画を読んでから了承する: {res['plan']}\n  approve --work {a.work} --plan-sha {res['plan_sha256']} "
              f"--run-name {res['run_name']}")
    _with(a, go)


def cmd_approve(a):
    def go(c):
        rd = c._current_round()
        if rd is None or "plan" not in rd["stages"]:
            raise ic.CycleError("先に plan")
        plan, sha = c._load_plan(rd)
        print("学習計画:")
        print("  run 名      :", plan["run_name"])
        print("  plan_sha256 :", sha)
        print("  コマンド    :", " ".join(plan["argv"]))
        print("  adapter     :", plan["expected_adapter_dir"])
        if sys.stdin.isatty() and not a.yes:
            got = input(f"この計画で 1 回だけ学習することを了承するなら run 名（{plan['run_name']}）を打ち込む: ").strip()
            if got != plan["run_name"]:
                raise ic.CycleError("了承しなかった")
        _print(c.approve(a.plan_sha, a.run_name, note=a.note or ""))
    _with(a, go)


def cmd_train(a):
    def go(c):
        res = c.train(execute=a.execute)
        _print(res)
        if res.get("dry_run"):
            print("\n表示だけ（学習していない）。本番学習が止まっているときに --execute を付ける")
    _with(a, go)


def cmd_register(a):
    _with(a, lambda c: _print(c.register(a.adapter_dir)))


def cmd_evaluate(a):
    def go(c):
        res = c.evaluate(a.cand_pred, base_pred=a.base_pred)
        brief = {k: res[k] for k in ("n", "pairs", "base", "cand", "delta", "evidence", "mcnemar_p", "failed", "hold", "verdict",
                                     "status")}
        brief["regressed_groups"] = [g for g in res["groups"] if g["regressed"]]
        _print(brief)
        d = os.path.join(c._round_dir(res["round"]), "evaluate")
        msg = {"candidate": f"改善候補: {os.path.join(d, 'candidate.json')}（本番には反映していない）",
               "simulated_candidate": f"模擬のサイクルの合格: {os.path.join(d, 'simulated_candidate.json')}（本物の候補ではない）",
               "held": f"保留（改善の根拠が足りない。候補 JSON は書いていない）: {os.path.join(d, 'hold.json')}",
               "rejected": "改善候補なし（候補 JSON は書いていない）"}[res["status"]]
        print("\n" + msg)
    _with(a, go)


def cmd_redo(a):
    _with(a, lambda c: _print({"moved": c.redo(a.stage, a.note)}))


def cmd_clear_halt(a):
    def go(c):
        c.clear_halt(a.note)
        _print(c.summary())
    _with(a, go, allow_halted=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-nice", action="store_true", help="nice 10 で動かさない")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def p(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.add_argument("--work", required=True, help="サイクルの作業フォルダ（state.json・audit.jsonl・round-NNN/）")
        s.set_defaults(func=fn)
        return s

    s = p("init", cmd_init, "サイクルを作る")
    s.add_argument("--dataset", required=True, help="make_lora_synth.py generate の出力（train / dev / eval / manifest / eval_lock）")
    s.add_argument("--expert", required=True, choices=sorted(ic.EXPERTS))
    s.add_argument("--domains", default=None, help="分野を上書き（既定 " +
                   "; ".join(f"{k}={','.join(v)}" for k, v in ic.EXPERTS.items()) + "）")
    s.add_argument("--name", default=None, help="run 名に入る名前（既定は --work の末尾）")
    s.add_argument("--baseline-adapter", default=None, help="基準の LoRA（省略で元の 8bit）")
    s.add_argument("--baseline-dev-pred", default=None, help="基準の dev 予測（あれば最初の evaluate で --base-pred が要らない）")
    s.add_argument("--set", action="append", help="設定 鍵=値（例 min_acc_gain=0.02, existing=heavy, with_base=false）")
    s.add_argument("--train-arg", action="append", help="train_h2o_student.py に足す引数（1 つずつ。例 --train-arg=--steps --train-arg=300）")

    p("status", cmd_status, "状態と次にすること")
    p("verify", cmd_verify, "監査記録の連鎖と出力の sha256 を照合する")
    s = p("analyze", cmd_analyze, "train の予測から弱点を抽出する（round を始める）")
    s.add_argument("--pred", required=True)
    s.add_argument("--model-label", default=None, help="予測のモデル（status の incumbent.label と同じであること）")
    p("remedial", cmd_remedial, "類題・品質監査・漏洩検査")
    s = p("plan", cmd_plan, "学習用の書き出しと学習計画")
    s.add_argument("--compat", action="store_true", help="学習側の分け方に通して数える（CPU。v2 を読むので数十秒）")
    s = p("approve", cmd_approve, "学習計画を了承する（毎回）")
    s.add_argument("--plan-sha", required=True)
    s.add_argument("--run-name", required=True)
    s.add_argument("--note", default="")
    s.add_argument("--yes", action="store_true", help="端末での打ち込みの確認を省く（--plan-sha と --run-name は要る）")
    s = p("train", cmd_train, "了承済みの計画で学習する（--execute のときだけ）")
    s.add_argument("--execute", action="store_true")
    s = p("register", cmd_register, "手で回した学習の adapter を登録する")
    s.add_argument("--adapter-dir", default=None, help="既定は計画の expected_adapter_dir")
    s = p("evaluate", cmd_evaluate, "dev で基準と比べ、改善の根拠がそろえば候補 JSON を書く")
    s.add_argument("--cand-pred", required=True)
    s.add_argument("--base-pred", default=None)
    s = p("redo", cmd_redo, "進行中の round の段階をやり直す（その段階以降を退避）")
    s.add_argument("--stage", required=True, choices=ic.STAGES)
    s.add_argument("--note", required=True)
    s = p("clear-halt", cmd_clear_halt, "異常停止を解除する（照合が通るときだけ）")
    s.add_argument("--note", required=True)

    a = ap.parse_args()
    if not a.no_nice:
        try:
            os.nice(10)
        except OSError:
            pass
    try:
        a.func(a)
    except ic.CycleError as e:
        print(f"エラー: {e}", file=sys.stderr)
        sys.exit(2)
    except ic.CycleHalt as e:
        print(f"停止: {e}（halted に記録した。status で確認、原因を直して clear-halt）", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
