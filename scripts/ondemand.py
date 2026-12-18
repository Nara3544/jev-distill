"""単一プロセス・オンデマンド推論の JSONL CLI（常駐不要）。

`route` はモデルを読まずに入力形式・ローカル画像・専門選択を確認する。
`predict` は `--load-model` を付けたときだけモデルを読み、JSONL（または標準入力 `-`）を
1 行ずつ処理して定型確率を JSONL で返す。処理終了時は自動で解放・終了する。

詳しい利用手順・GPU 実機試験手順は ONDEMAND.md を参照。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from jevdistill import expert_router as er  # noqa: E402
from jevdistill import ondemand as od  # noqa: E402


def training_running() -> bool:
    """本番学習（train_h2o_student.py）との GPU/メモリ競合を避けるための簡易確認。"""
    try:
        out = subprocess.run(["pgrep", "-f", "train_h2o_student.py"], capture_output=True, text=True, timeout=5)
        return bool(out.stdout.strip())
    except Exception:
        return False


def _iter_requests(input_path: str) -> Iterable[tuple[int, str]]:
    """JSONL（または配列・単一 JSON ファイル）から (行番号, raw_text_or_line) を返す。"""
    if input_path == "-":
        for lineno, line in enumerate(iter(sys.stdin.readline, ""), 1):
            s = line.strip()
            if s:
                yield lineno, s
        return

    path = Path(input_path)
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        arr = json.loads(text)
        if not isinstance(arr, list):
            raise od.OnDemandInputError("JSON 配列の形式が不正です")
        for idx, obj in enumerate(arr, 1):
            yield idx, json.dumps(obj, ensure_ascii=False)
        return
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            yield 1, json.dumps(obj, ensure_ascii=False)
            return
    except json.JSONDecodeError:
        pass
    for lineno, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s:
            yield lineno, s


def _emit(out_fp, obj: dict[str, Any]) -> None:
    out_fp.write(json.dumps(obj, ensure_ascii=False) + "\n")
    out_fp.flush()


def _build_config(args: argparse.Namespace) -> od.OnDemandConfig:
    prefer = tuple(x.strip() for x in (getattr(args, "prefer", "") or "").split(",") if x.strip())
    prefix_entries = 0 if (args.single_shot or args.no_prefix_cache) else args.prefix_cache_entries
    vision_bytes = 0 if args.no_vision_cache else (args.vision_cache_mib << 20)
    vision_count = 0 if args.no_vision_cache else args.vision_cache_count
    return od.OnDemandConfig(
        model_dir=args.model,
        state_dir=args.state_dir,
        adapter_dir=args.adapter,
        prefer=prefer,
        max_resident_bytes=args.max_resident_mb << 20,
        max_resident=args.max_resident,
        max_pending=args.max_pending,
        mlx_cache_limit_bytes=args.mlx_cache_limit_mib << 20,
        vision_cache_count=vision_count,
        vision_cache_bytes=vision_bytes,
        prefix_cache_entries=prefix_entries,
        prefix_cache_bytes=args.prefix_cache_mib << 20,
        prefix_min_tokens=args.prefix_min_tokens,
        prefill_chunk=args.prefill_chunk,
        cache_labels=not args.no_cache_labels,
        single_shot_no_cache=True,
        adaptive_resolution=not args.fixed_resolution,
        idle_unload_s=None if args.idle_unload_s == 0 else args.idle_unload_s,
    )


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--input", required=True, help="入力 JSONL / JSON（- で標準入力）")
    p.add_argument("--output", default="-", help="出力 JSONL（- で標準出力）")
    p.add_argument("--model", default=od.DEFAULT_MODEL, help="ベースモデルディレクトリ")
    p.add_argument("--state-dir", default=None, help="expert_router の state ディレクトリ（省略時はベースモデルのみ）")
    p.add_argument("--adapter", default=None, help="単体 LoRA ディレクトリ（--state-dir 未使用時のみ）")
    p.add_argument("--task", choices=(*er.EXPERTS, er.BASE), default=None, help="明示タスク")
    p.add_argument("--prefer", default="", help="画像+操作で曖昧なときの優先順（例: operation,image）")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_route = sub.add_parser("route", help="モデルを読まずに入力・ローカル画像・選択だけを確認する")
    _add_common_args(p_route)

    p_pred = sub.add_parser("predict", help="オンデマンド推論を実行する（実重み読込には --load-model が必要）")
    _add_common_args(p_pred)
    p_pred.add_argument("--load-model", action="store_true", help="H2O モデル読み込みを明示許可する")
    p_pred.add_argument("--cpu", action="store_true", help="MLX 既定デバイスを CPU に固定する")
    p_pred.add_argument("--allow-during-training", action="store_true", help="学習プロセス検知時の停止を無効化する")
    p_pred.add_argument("--mlx-cache-limit-mib", type=int, default=1024, help="MLX 再利用キャッシュ上限 MiB（既定 1024 = 1 GiB）")
    p_pred.add_argument("--vision-cache-mib", type=int, default=256, help="画像特徴 LRU 上限 MiB（既定 256）")
    p_pred.add_argument("--vision-cache-count", type=int, default=256, help="画像特徴 LRU 件数上限（既定 256）")
    p_pred.add_argument("--prefix-cache-entries", type=int, default=0, help="LM 接頭辞キャッシュ保持件数（既定 0、0 で無効）")
    p_pred.add_argument("--prefix-cache-mib", type=int, default=256, help="LM 接頭辞キャッシュ上限 MiB（既定 256）")
    p_pred.add_argument("--prefix-min-tokens", type=int, default=256, help="接頭辞キャッシュを使う最小トークン数（既定 256）")
    p_pred.add_argument("--prefill-chunk", type=int, default=4096, help="prefill チャンク長（既定 4096）")
    p_pred.add_argument("--idle-unload-s", type=float, default=90.0, help="無通信アイドル解放秒数（0 で無効、既定 90）")
    p_pred.add_argument("--single-shot", action="store_true", help="接頭辞保存を無効化し、単発 cache=None 経路を使う")
    p_pred.add_argument("--no-prefix-cache", action="store_true", help="LM 接頭辞キャッシュを無効化する")
    p_pred.add_argument("--no-vision-cache", action="store_true", help="画像特徴キャッシュを無効化する")
    p_pred.add_argument("--fixed-resolution", action="store_true", help="全画像で通常の高解像度を維持")
    p_pred.add_argument("--no-cache-labels", action="store_true", help="label_rows キャッシュを無効化する")
    p_pred.add_argument("--max-resident-mb", type=int, default=512, help="ExpertRouter の常駐 LoRA 上限 MiB")
    p_pred.add_argument("--max-resident", type=int, default=3, help="ExpertRouter の常駐 LoRA 件数上限")
    p_pred.add_argument("--max-pending", type=int, default=16, help="同時待ち要求の上限")
    p_pred.add_argument("--warmup", action="store_true", help="入力読込前にモデルをロードする")
    p_pred.add_argument("--stats", action="store_true", help="終了時にランタイム統計を stderr へ出力する")
    return ap.parse_args(argv)


def main(
    argv: list[str] | None = None,
    *,
    student_factory: Callable[[], Any] | None = None,
    backend_factory: Callable[[Any], er.Backend] | None = None,
    mlx_set_cache_limit_fn: Callable[[int], Any] | None = None,
    mlx_clear_cache_fn: Callable[[], Any] | None = None,
) -> int:
    args = _parse_args(argv)
    base_dir = None if args.input == "-" else str(Path(args.input).resolve().parent)

    if args.cmd == "route":
        prefer = tuple(x.strip() for x in args.prefer.split(",") if x.strip())
        cfg = od.OnDemandConfig(
            model_dir=args.model,
            state_dir=args.state_dir,
            adapter_dir=args.adapter,
            prefer=prefer,
            idle_unload_s=None,
        )
        engine = od.OnDemandEngine(cfg)
        had_error = False
        out_fp = sys.stdout if args.output == "-" else open(args.output, "w", encoding="utf-8")
        try:
            for lineno, raw in _iter_requests(args.input):
                try:
                    obj = json.loads(raw)
                    row, task, opts = od.split_request_envelope(obj, default_task=args.task)
                    clean = od.validate_row(row, max_images=cfg.max_images, base_dir=base_dir)
                    dec = engine.decide(clean, task=task)
                    _emit(
                        out_fp,
                        {
                            "id": clean.get("id"),
                            "ok": True,
                            "decision": dec.to_dict(),
                            "n_images": len(clean.get("images") or []),
                            "reuse_prefix": opts["reuse_prefix"],
                            "use_vision_cache": opts["use_vision_cache"],
                        },
                    )
                except Exception as exc:
                    had_error = True
                    _emit(out_fp, {"line": lineno, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            if out_fp is not sys.stdout:
                out_fp.close()
        return 1 if had_error else 0

    # predict
    if student_factory is None and not args.load_model:
        print(
            "predict は H2O の重みを読み込みます。本番学習と同時に動かさないでください。"
            "実行するときは --load-model を付けます（CPU 模擬は --cpu）。",
            file=sys.stderr,
        )
        return 2

    if args.state_dir and args.adapter:
        print("--state-dir と --adapter は同時に指定できません", file=sys.stderr)
        return 2

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

    def conflict_check() -> None:
        if student_factory is None and not args.cpu and not args.allow_during_training and training_running():
            raise od.OnDemandConflictError(
                "train_h2o_student.py が実行中です。GPU・メモリ競合を避けるため停止しました（--allow-during-training で無視）。"
            )

    if student_factory is None and args.cpu:
        import mlx.core as mx

        mx.set_default_device(mx.cpu)

    cfg = _build_config(args)
    engine = od.OnDemandEngine(
        cfg,
        student_factory=student_factory,
        backend_factory=backend_factory,
        mlx_set_cache_limit_fn=mlx_set_cache_limit_fn,
        mlx_clear_cache_fn=mlx_clear_cache_fn,
        conflict_check_fn=conflict_check,
    )

    had_error = False
    out_fp = sys.stdout if args.output == "-" else open(args.output, "w", encoding="utf-8")
    try:
        with engine:
            if args.warmup:
                engine.warmup()
            for lineno, raw in _iter_requests(args.input):
                try:
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and "cmd" in obj and "row" not in obj:
                        cmd = obj["cmd"]
                        if cmd == "ping":
                            _emit(out_fp, {"ok": True, "cmd": "ping", "loaded": engine.is_loaded})
                        elif cmd == "status":
                            _emit(out_fp, {"ok": True, "cmd": "status", "status": engine.status()})
                        elif cmd == "unload":
                            released = engine.unload()
                            _emit(out_fp, {"ok": True, "cmd": "unload", "released": released})
                        else:
                            raise od.OnDemandInputError(f"不明な cmd です: {cmd!r}")
                        continue

                    row, task, opts = od.split_request_envelope(obj, default_task=args.task)
                    res = engine.predict(
                        row,
                        task=task,
                        reuse_prefix=False if args.single_shot else opts["reuse_prefix"],
                        use_vision_cache=opts["use_vision_cache"],
                        base_dir=base_dir,
                    )
                    _emit(out_fp, res)
                except od.OnDemandConflictError as exc:
                    print(f"error: {exc}", file=sys.stderr)
                    return 3
                except Exception as exc:
                    had_error = True
                    _emit(out_fp, {"line": lineno, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
            if args.stats:
                print(json.dumps(engine.status(), ensure_ascii=False, indent=1), file=sys.stderr)
    except od.OnDemandConflictError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except er.RouterError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if out_fp is not sys.stdout:
            out_fp.close()
    return 1 if had_error else 0


if __name__ == "__main__":
    sys.exit(main())
