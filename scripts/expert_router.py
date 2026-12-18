"""専門 LoRA ルーターの CLI（登録・承認・履歴・戻し・選択の確認）。

predict 以外はモデルを読み込まない。predict は --load-model を付けたときだけ H2O を読み込む。
詳しい手順は EXPERT_ROUTER.md。
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jevdistill import expert_router as er  # noqa: E402

DEFAULT_STATE = ROOT / "expert_router_state"


def _print(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True))


def _rows(path):
    text = Path(path).read_text(encoding="utf-8") if path != "-" else sys.stdin.read()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    return obj if isinstance(obj, list) else [obj]


def _split(req, task):
    """{"task": ..., "row": {...}} の包みか、素の行。包みの task は --task より弱い。"""
    if isinstance(req, dict) and set(req) <= {"task", "row"} and "row" in req:
        return req["row"], task if task is not None else req.get("task")
    return req, task


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", default=str(DEFAULT_STATE))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="基盤の身元（相対パスと .h2o_revision）で登録簿を作る")
    p.add_argument("--base-model-dir", default=str(ROOT / "models" / "h2o-lightning-4b-8bit"))
    p = sub.add_parser("submit", help="自動改善担当の候補 JSON を受け取る（有効化はしない）")
    p.add_argument("candidate")
    p.add_argument("--submitted-by", default="auto-improver")
    sub.add_parser("list", help="専門ごとの有効版と候補の一覧")
    p = sub.add_parser("show")
    p.add_argument("entry")
    p = sub.add_parser("approve", help="人による明示承認。sha256 の全桁を --confirm-sha256 に打つ")
    p.add_argument("entry")
    p.add_argument("--approver", required=True)
    p.add_argument("--confirm-sha256", required=True)
    p.add_argument("--note", default="")
    p = sub.add_parser("reject")
    p.add_argument("entry")
    p.add_argument("--approver", required=True)
    p.add_argument("--reason", default="")
    p = sub.add_parser("rollback", help="一つ前の有効版（または --to）へ戻す")
    p.add_argument("expert", choices=er.EXPERTS)
    p.add_argument("--approver", required=True)
    p.add_argument("--to")
    p = sub.add_parser("deactivate", help="専門を外して元モデルで答える")
    p.add_argument("expert", choices=er.EXPERTS)
    p.add_argument("--approver", required=True)
    p = sub.add_parser("history")
    p.add_argument("--expert", choices=er.EXPERTS)
    p.add_argument("--limit", type=int)
    sub.add_parser("verify", help="保管庫の全版の sha256 と互換性を検査し直す")
    for name in ("route", "predict"):
        p = sub.add_parser(name, help="選択だけ確かめる（モデルは読まない）" if name == "route"
                           else "H2O を読み込んで推論する（--load-model が要る）")
        p.add_argument("--input", required=True, help="行の JSON / JSONL / 配列（- で標準入力）")
        p.add_argument("--task", help="明示タスク: image | operation | ja | base")
        p.add_argument("--prefer", default="", help="画像+操作で曖昧なときの優先順（例: operation,image）。既定は元モデル")
    p.add_argument("--load-model", action="store_true")
    p.add_argument("--cpu", action="store_true", help="MLX を CPU で動かす")
    p.add_argument("--max-resident-mb", type=int, default=512)
    p.add_argument("--max-resident", type=int, default=3)
    args = ap.parse_args(argv)

    reg = er.Registry(args.state_dir)
    prefer = tuple(x for x in getattr(args, "prefer", "").split(",") if x)
    try:
        if args.cmd == "init":
            _print(reg.init(er.base_identity(args.base_model_dir))["base"])
        elif args.cmd == "submit":
            cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
            entry, new = reg.submit(cand, submitted_by=args.submitted_by)
            _print({"new": new, "entry": entry,
                    "next": "人が確認後: approve %s --approver NAME --confirm-sha256 %s" % (entry["id"], entry["adapter_sha256"])})
        elif args.cmd == "list":
            snap = reg.snapshot()
            _print({"base": snap["base"], "generation": snap["generation"],
                    "experts": snap["experts"],
                    "entries": {k: {x: v[x] for x in ("expert", "status", "adapter_sha256", "submitted_at")}
                                for k, v in snap["entries"].items()}})
        elif args.cmd == "show":
            _print(reg.snapshot()["entries"][args.entry])
        elif args.cmd == "approve":
            _print(reg.approve(args.entry, args.approver, args.confirm_sha256, note=args.note))
        elif args.cmd == "reject":
            _print(reg.reject(args.entry, args.approver, reason=args.reason))
        elif args.cmd == "rollback":
            _print(reg.rollback(args.expert, args.approver, to=args.to))
        elif args.cmd == "deactivate":
            reg.deactivate(args.expert, args.approver)
            _print({"expert": args.expert, "active": None})
        elif args.cmd == "history":
            for ev in reg.history(expert=args.expert, limit=args.limit):
                print(json.dumps(ev, ensure_ascii=False, sort_keys=True))
        elif args.cmd == "verify":
            res = reg.verify_all()
            _print(res)
            return 0 if all(v == "ok" for v in res.values()) else 1
        elif args.cmd == "route":
            snap = reg.snapshot()
            for req in _rows(args.input):
                row, task = _split(req, args.task)
                print(json.dumps(er.select(row, snap, task=task, prefer=prefer).to_dict(), ensure_ascii=False))
        elif args.cmd == "predict":
            if not args.load_model:
                print("predict は H2O の重みを読み込みます。本番学習と同時に動かさないでください。"
                      "実行するときは --load-model を付けます。", file=sys.stderr)
                return 2
            os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            import mlx.core as mx
            if args.cpu:
                mx.set_default_device(mx.cpu)
            from jevdistill.h2o_student import H2OStudent
            student = H2OStudent()
            router = er.ExpertRouter(er.MLXBackend(student), reg, max_resident_bytes=args.max_resident_mb << 20,
                                     max_resident=args.max_resident, prefer=prefer)
            with router:
                for req in _rows(args.input):
                    row, task = _split(req, args.task)
                    p, d = router.predict(row, task=task)
                    print(json.dumps({"p": p, "decision": d.to_dict()}, ensure_ascii=False))
    except er.RouterError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
