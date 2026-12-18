"""2 段階解像度カスケード（施策 4）の検証・実機 A/B 比較 CLI。

既定の ``--mode cpu`` は実モデルの重みや GPU を一切使わず、次の CPU 検証を実行する:
  1. 公開評価セット（``screens-v3`` / ``ui32``、存在時）に対する入力限定ルーティング検査
     （正解・タグ除去前後での完全一致確認。``independent-bench`` / ``incoming`` は参照しない）。
  2. 過信誤答（細字数値・進捗など）を含む CPU 模擬ベンチでの閾値掃引比較
     （高確信誤答・ペア退行・速度・確率校正 ECE/MCE/Brier/NLL）。
  3. MLX CPU 上の偽 ``H2OStudent`` による ``FeatureCache`` / ``DiskFeatureCache`` 混同防止と
     例外時の設定復元検証。

後日、本番学習停止後に実機 GPU で比較するときは ``--mode gpu`` を使う:
  .venv-h2o/bin/python scripts/check_vision_cascade.py --mode gpu --out results/vision-cascade-ab.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from jevdistill import comparison, h2o_eval, ui32  # noqa: E402
from jevdistill.vision_cascade import (  # noqa: E402
    CascadeConfig,
    VisionCascade,
    compare_cascade_runs,
    detect_high_res_cues,
    input_view,
    sanitized_input_row,
)

# 最終評価 1000 問・保留教材は禁止のため、参照を明示的に拒否する
FORBIDDEN_PATH_PARTS = ("independent-bench", "incoming", "hydrogen")


def _assert_allowed_path(path: str | os.PathLike[str]) -> None:
    norm = os.path.normpath(os.fspath(path)).replace("\\", "/")
    parts = set(norm.split("/"))
    for bad in FORBIDDEN_PATH_PARTS:
        if bad in parts:
            raise ValueError(f"禁止されたデータ領域は使用できません: {path}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--mode",
        choices=("cpu", "gpu", "compare-jsonl"),
        default="cpu",
        help="cpu: 重みなし CPU 模擬検証（既定）／ gpu: 実機 A/B 計測 ／ compare-jsonl: 予測 JSONL 同士の比較",
    )
    ap.add_argument("--model", default=str(ROOT / "models" / "h2o-lightning-4b-8bit"))
    ap.add_argument("--adapter", default=None, help="任意の LoRA アダプタディレクトリ")
    ap.add_argument("--image-only-adapter", action="store_true", help="画像入力にのみアダプタを適用（ImageRoute）")
    ap.add_argument("--sets", default="screens,ui32", help="gpu モードで評価するセット（screens, ui32）")
    ap.add_argument("--screens", default=str(ROOT / "data" / "screens-v3" / "eval.jsonl"))
    ap.add_argument("--ui32", default=str(ROOT / "data" / "ui32" / "eval.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="各セットの上限行数（0 で全件）")
    ap.add_argument("--low-max-pixels", type=int, default=393216)
    ap.add_argument("--high-max-pixels", type=int, default=1638400)
    ap.add_argument("--thresholds", default="0.80,0.85,0.88,0.90", help="掃引する min_confidence（カンマ区切り）")
    ap.add_argument("--primary-threshold", type=float, default=0.88, help="高確信誤答の主基準閾値")
    ap.add_argument("--min-margin", type=float, default=0.20, help="上位 2 択確率差の下限")
    ap.add_argument("--no-pre-escalate", action="store_true", help="入力ベースの事前高解像度直行を無効にする")
    ap.add_argument("--also-confidence-only", action="store_true", help="事前直行あり/なしの両方を比較する")
    ap.add_argument("--include-low-only", action="store_true", help="低解像度固定（エスカレーションなし）の参考値も測る")
    ap.add_argument("--repeat-cache-mib", type=int, default=256, help="画像特徴メモリキャッシュ上限（MiB, 0で無効）")
    ap.add_argument("--cache-limit-gb", type=float, default=2.0, help="gpu モード時の MLX キャッシュ上限（GB）")
    ap.add_argument("--allow-concurrent", action="store_true", help="train_h2o_student 稼働中でも gpu モードを許可")
    ap.add_argument("--base-jsonl", default="", help="compare-jsonl モードの基準予測 JSONL")
    ap.add_argument("--cand-jsonl", default="", help="compare-jsonl モードの候補予測 JSONL")
    ap.add_argument("--out", default="", help="結果 JSON の保存先（gpu の既定は results/vision-cascade-ab.json）")
    ap.add_argument("--quiet", action="store_true", help="詳細表示を抑える")
    return ap


def _running_training_pids() -> list[int]:
    try:
        r = subprocess.run(["pgrep", "-f", "train_h2o_student.py"], capture_output=True, text=True, check=False)
    except OSError:
        return []
    if r.returncode != 0:
        return []
    mine = {os.getpid(), os.getppid()}
    return [int(line.strip()) for line in r.stdout.splitlines() if line.strip().isdigit() and int(line.strip()) not in mine]


def _read_jsonl(path: str | os.PathLike[str], limit: int = 0) -> list[dict[str, Any]]:
    _assert_allowed_path(path)
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if limit and len(rows) > limit:
        rng = random.Random(comparison.SAMPLE_SEED)
        rows = rng.sample(rows, limit)
    return rows


def _parse_thresholds(raw: str) -> list[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError("At least one threshold is required")
    for v in vals:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"Threshold must be in [0, 1], got {v}")
    return vals


def _record_from_row(
    row: Mapping[str, Any],
    p: Sequence[float],
    ms: float,
    decision: Any,
    n_tokens: int,
) -> dict[str, Any]:
    dec_dict = decision.to_dict() if hasattr(decision, "to_dict") else dict(decision or {})
    return {
        "id": row["id"],
        "pair_id": row.get("pair_id"),
        "template": row.get("template") or row.get("source") or row.get("family"),
        "eval_tags": list(row.get("eval_tags") or []),
        "heldout_template": bool(row.get("heldout_template")),
        "heldout_font": row.get("font", "train_fonts") != "train_fonts",
        "has_image": bool(row.get("images")),
        "gold": row.get("gold"),
        "p": [float(x) for x in p],
        "ms": float(ms),
        "n_tokens": int(n_tokens),
        "decision": dec_dict,
        "ui32": row.get("ui32"),
    }


def _total_tokens_from_decision(dec: Any, fallback_tokens: int) -> int:
    if dec is None:
        return int(fallback_tokens)
    low_tok = getattr(dec, "low_n_tokens", None)
    high_tok = getattr(dec, "high_n_tokens", None)
    if low_tok is not None or high_tok is not None:
        return int(low_tok or 0) + int(high_tok or 0)
    return int(fallback_tokens)


def run_predictor_records(
    predictor: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    use_vision_cache: bool = False,
    jsonl_path: Path | None = None,
) -> list[dict[str, Any]]:
    """``VisionCascade`` を使って各行を推論し、比較用のレコード列を返す。"""
    records: list[dict[str, Any]] = []
    f_out = jsonl_path.open("w", encoding="utf-8") if jsonl_path is not None else None
    try:
        for row in rows:
            t0 = time.perf_counter()
            p, dec = predictor.predict_row(row, use_vision_cache=use_vision_cache)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            n_tok = _total_tokens_from_decision(dec, 0)
            rec = _record_from_row(row, p, dt_ms, dec, n_tok)
            records.append(rec)
            if f_out is not None:
                f_out.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                f_out.flush()
    finally:
        if f_out is not None:
            f_out.close()
    return records


def audit_input_only_routing(rows: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
    """正解・タグを削った入力と元行とで事前判定が 100% 一致することを検証し、分布を返す。"""
    cue_counts: dict[str, int] = {}
    pre_escalated = 0
    mismatches = 0
    for row in rows:
        cues_full = detect_high_res_cues(input_view(row))
        cues_sanitized = detect_high_res_cues(input_view(sanitized_input_row(row)))
        if cues_full != cues_sanitized:
            mismatches += 1
        if cues_full:
            pre_escalated += 1
            for c in cues_full:
                cue_counts[c] = cue_counts.get(c, 0) + 1
    if mismatches:
        raise AssertionError(f"{name}: sanitized input routing mismatch count={mismatches}")
    return {
        "dataset": name,
        "n": len(rows),
        "pre_escalated": pre_escalated,
        "pre_escalation_rate": (pre_escalated / len(rows)) if rows else 0.0,
        "cue_counts": dict(sorted(cue_counts.items())),
        "leak_free_verified": True,
    }


# ------------------------------------------------------------------ CPU 模擬環境
class _SyntheticSimStudent:
    """実重み・GPU なしでカスケードの振る舞い（速度・過信誤答・設定復元）を再現する CPU 模擬生徒。"""

    def __init__(
        self,
        profiles: Mapping[str, Mapping[str, list[float]]],
        low_max_pixels: int = 393216,
        high_max_pixels: int = 1638400,
    ):
        self.profiles = dict(profiles)
        self.min_pixels = 65536
        self.max_pixels = high_max_pixels
        self.low_max_pixels = low_max_pixels
        self.high_max_pixels = high_max_pixels
        self.model = SimpleNamespace(training=False)

    def prepare(self, row: Mapping[str, Any]) -> dict[str, Any]:
        is_low = self.max_pixels <= self.low_max_pixels
        n_tok = 420 if is_low else 1040
        img_key = row["images"][0]
        return {
            "img_key": img_key,
            "pixel_values": "sim_pv_low" if is_low else "sim_pv_high",
            "max_pixels": self.max_pixels,
            "n_tokens": n_tok,
            "perm": [0, 1],
        }

    def predict(self, prep: Mapping[str, Any], use_vision_cache: bool = False) -> list[float]:
        del use_vision_cache
        # 模擬レイテンシ（低解像度 ~1.2 ms, 高解像度 ~3.2 ms で CPU 模擬でも相対比を計測可能にする）
        is_low = prep["max_pixels"] <= self.low_max_pixels
        time.sleep(0.0012 if is_low else 0.0032)
        profile = self.profiles[prep["img_key"]]
        return list(profile["low_p"] if is_low else profile["high_p"])


def _build_synthetic_cpu_rows() -> tuple[list[dict[str, Any]], dict[str, dict[str, list[float]]]]:
    """通常UI・曖昧UI・細字数値（過信リスク）・進捗バーを含む対照ペア 24 問（12 ペア）を作る。"""
    cases = [
        # (template, eval_tags, q_instr, high_p, low_p, gold) — すべて 2 問 1 ペア
        ("save_result", [], "画面を見て答える: 変更は保存されたか", [0.95, 0.05], [0.95, 0.05], [1.0, 0.0]),
        ("save_result", [], "画面を見て答える: 変更は保存されたか", [0.05, 0.95], [0.05, 0.95], [0.0, 1.0]),
        ("badge_tab", [], "画面を見て答える: 未読の赤いバッジが付いているタブはどれか", [0.94, 0.06], [0.94, 0.06], [1.0, 0.0]),
        ("badge_tab", [], "画面を見て答える: 未読の赤いバッジが付いているタブはどれか", [0.06, 0.94], [0.06, 0.94], [0.0, 1.0]),
        # 曖昧で低解像度では低確信 -> 確信度ゲートで高解像度へエスカレーションし救済
        ("error_field", ["small_text"], "画面を見て答える: 入力エラーが出ている欄はどれか", [0.92, 0.08], [0.62, 0.38], [1.0, 0.0]),
        ("error_field", ["small_text"], "画面を見て答える: 入力エラーが出ている欄はどれか", [0.09, 0.91], [0.41, 0.59], [0.0, 1.0]),
        ("which_button", ["position_swap", "similar_buttons"], "画面を見て、押すべきボタンの位置を答える", [0.91, 0.09], [0.74, 0.26], [1.0, 0.0]),
        ("which_button", ["position_swap", "similar_buttons"], "画面を見て、押すべきボタンの位置を答える", [0.10, 0.90], [0.22, 0.78], [0.0, 1.0]),
        # 細字数値の過信誤答リスク: 低解像度だと数字が潰れて高確信誤答 (0.93 で誤答) するケース -> 入力判定で事前回避
        ("amount_check", ["digits", "small_text"], "画面を見て答える: 合計金額は予算の 70,000円 を超えているか", [0.93, 0.07], [0.07, 0.93], [1.0, 0.0]),
        ("amount_check", ["digits", "small_text"], "画面を見て答える: 合計金額は予算の 70,000円 を超えているか", [0.08, 0.92], [0.09, 0.91], [0.0, 1.0]),
        # 進捗バー: 低解像度でバー端が潰れて誤答高確信 -> 入力判定で事前回避
        ("progress", ["digits", "small_text"], "画面を見て答える: 処理の進み具合（バーの長さ）", [0.90, 0.10], [0.11, 0.89], [1.0, 0.0]),
        ("progress", ["digits", "small_text"], "画面を見て答える: 処理の進み具合（バーの長さ）", [0.12, 0.88], [0.15, 0.85], [0.0, 1.0]),
        # 明確なトグル・同意・バナー・選択（低解像度で高速確定）
        ("toggle", [], "画面を見て答える: 「自動ログアウト」の設定はオンになっているか", [0.96, 0.04], [0.95, 0.05], [1.0, 0.0]),
        ("toggle", [], "画面を見て答える: 「自動ログアウト」の設定はオンになっているか", [0.04, 0.96], [0.05, 0.95], [0.0, 1.0]),
        ("consent", [], "画面を見て答える: チェックボックスにチェックが入っているか", [0.97, 0.03], [0.96, 0.04], [1.0, 0.0]),
        ("consent", [], "画面を見て答える: チェックボックスにチェックが入っているか", [0.03, 0.97], [0.04, 0.96], [0.0, 1.0]),
        ("banner", ["heldout_template"], "画面を見て答える: 画面上部に出ているお知らせの種類", [0.93, 0.07], [0.89, 0.11], [1.0, 0.0]),
        ("banner", ["heldout_template"], "画面を見て答える: 画面上部に出ているお知らせの種類", [0.07, 0.93], [0.11, 0.89], [0.0, 1.0]),
        ("send_enabled", [], "画面を見て答える: 今、「提出」ボタンを押せる状態か", [0.95, 0.05], [0.94, 0.06], [1.0, 0.0]),
        ("send_enabled", [], "画面を見て答える: 今、「提出」ボタンを押せる状態か", [0.05, 0.95], [0.06, 0.94], [0.0, 1.0]),
        ("radio_selected", [], "画面を見て答える: 「支払い方法」で選ばれている項目はどれか", [0.94, 0.06], [0.93, 0.07], [1.0, 0.0]),
        ("radio_selected", [], "画面を見て答える: 「支払い方法」で選ばれている項目はどれか", [0.06, 0.94], [0.07, 0.93], [0.0, 1.0]),
        # 追加の境界数字チェック
        ("deadline_check", ["digits", "small_text"], "締切までに提出された申請はどちらですか。", [0.91, 0.09], [0.12, 0.88], [1.0, 0.0]),
        ("deadline_check", ["digits", "small_text"], "締切までに提出された申請はどちらですか。", [0.11, 0.89], [0.14, 0.86], [0.0, 1.0]),
    ]
    rows: list[dict[str, Any]] = []
    profiles: dict[str, dict[str, list[float]]] = {}
    for idx, (tmpl, tags, instr, hp, lp, gold) in enumerate(cases):
        pair_idx = idx // 2
        img_name = f"sim_nonexistent_{idx}.png"
        profiles[img_name] = {"high_p": hp, "low_p": lp}
        rows.append({
            "id": f"sim-{pair_idx:02d}-{tmpl}-{idx % 2}",
            "pair_id": f"sim-{pair_idx:02d}-{tmpl}",
            "template": tmpl,
            "eval_tags": tags,
            "heldout_template": "heldout_template" in tags,
            "images": [img_name],  # 実ファイル不要の模擬パス
            "state": "業務アプリのスクリーンショット。",
            "q": {"type": "noul", "instructions": instr, "criteria": {"true": "はい", "false": "いいえ"}},
            "gold": gold,
        })
    return rows, profiles


def _verify_mlx_cpu_cache_and_restore(low_max_pixels: int, high_max_pixels: int) -> dict[str, Any]:
    """MLX を CPU 固定にし、偽 H2OStudent でキャッシュ混同防止と例外復元を確かめる。"""
    try:
        import mlx.core as mx
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        return {"skipped": f"optional dependency missing: {exc}"}

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        from PIL import Image

        from jevdistill.feature_cache import FeatureCache
        from jevdistill.h2o_student import H2OStudent

        st = object.__new__(H2OStudent)
        tower_calls: list[tuple[int, int]] = []

        def tower(pv, grid):
            tower_calls.append((int(pv.shape[0]), st.max_pixels))
            return pv * (1.0 if st.max_pixels <= low_max_pixels else 2.0), None

        tower.patch_embed = SimpleNamespace(proj=SimpleNamespace(weight=mx.zeros((1,), dtype=mx.float32)))
        st.model = SimpleNamespace(vision_tower=tower, training=False)
        st.processor = SimpleNamespace(image_processor=SimpleNamespace(to_dict=lambda: {"patch_size": 16}))
        st.min_pixels = 65536
        st.max_pixels = high_max_pixels
        st._vision_cache = FeatureCache(16, 4 << 20)
        st._vision_disk_cache = None
        st._vision_disk_enabled = False
        st._vision_fp_cache = None
        st._processor_fp_entry = None

        with tempfile.TemporaryDirectory() as tmp:
            st.configure_disk_cache(tmp, max_bytes=4 << 20, max_count=16)
            st.set_disk_cache_enabled(True)
            img_path = os.path.join(tmp, "big.png")
            Image.new("RGB", (1024, 768), (12, 34, 56)).save(img_path)

            def fake_prepare(row):
                del row
                with Image.open(img_path) as im:
                    key = st._vision_source_key([im])
                if st.max_pixels <= low_max_pixels:
                    pv = mx.full((2, 4), 1.0, dtype=mx.float32)
                    grid = mx.array([[1, 2, 2]])
                    tok = 384
                else:
                    pv = mx.full((4, 4), 1.0, dtype=mx.float32)
                    grid = mx.array([[1, 4, 4]])
                    tok = 1024
                return {"pixel_values": pv, "grid": grid, "image_key": key, "n_tokens": tok, "perm": [0, 1]}

            def fake_predict(prep, use_vision_cache=False):
                if use_vision_cache:
                    feats = st._image_features(prep)
                else:
                    feats, _ = tower(prep["pixel_values"], prep["grid"])
                # 低解像度では曖昧 [0.60, 0.40]、高解像度では確信 [0.95, 0.05]
                return [0.60, 0.40] if int(feats.shape[0]) == 2 else [0.95, 0.05]

            st.prepare = fake_prepare
            st.predict = fake_predict

            cascade = VisionCascade.opt_in(
                st,
                low_max_pixels=low_max_pixels,
                high_max_pixels=high_max_pixels,
                min_confidence=0.88,
            )
            row = {"id": "cpu-mlx-1", "images": [img_path], "state": "画面", "q": {"type": "noul", "instructions": "保存されたか"}}
            p1, dec1 = cascade.predict_row(row, use_vision_cache=True)
            assert dec1.escalated and dec1.stage == "escalated_high"
            assert st.max_pixels == high_max_pixels
            assert len(tower_calls) == 2
            # 2 回目は同一画像で低・高ともキャッシュヒットし tower が増えないこと
            p2, dec2 = cascade.predict_row(row, use_vision_cache=True)
            assert p1 == p2 and dec2.escalated
            assert len(tower_calls) == 2
            assert st._vision_cache.hits == 2 and st._vision_cache.misses == 2

            # 例外時に max_pixels / min_pixels が必ず復元されること
            def failing_predict(prep, use_vision_cache=False):
                del prep, use_vision_cache
                raise RuntimeError("boom during low pass")

            st.predict = failing_predict
            restored_after_error = False
            try:
                cascade.predict_row(row, use_vision_cache=True)
            except RuntimeError:
                restored_after_error = (st.max_pixels == high_max_pixels and st.min_pixels == 65536)
            assert restored_after_error

            return {
                "mlx_device": str(mx.default_device()),
                "tower_calls_after_2_runs": len(tower_calls),
                "cache_stats": st._vision_cache.stats(),
                "disk_cache_writes": st._vision_disk_cache.writes,
                "restored_max_pixels": st.max_pixels,
                "restored_after_error": restored_after_error,
            }
    finally:
        mx.set_default_device(prev_dev)


def _format_summary_line(label: str, rep: Mapping[str, Any]) -> str:
    bc, cc = rep["base_calibration"], rep["cand_calibration"]
    sp = rep["speed"]
    hc = rep["high_confidence_errors"]
    reg = rep["regressions"]
    cas = rep["cascade"]
    p50_spd = sp["speedup_p50"]
    return (
        f"[{label}] gate={rep['gate']['status']} "
        f"acc={cc['acc']:.3f} (base={bc['acc']:.3f}) "
        f"pair_acc={reg['cand_pair_acc'] if reg['cand_pair_acc'] is not None else '-'} "
        f"pair_reg={len(reg['pair_regressions'])} "
        f"hc_err@{hc['primary_threshold']:.2f}={hc['cand_primary_errors']} "
        f"(new={len(hc['new_high_conf_errors'])}, low_escape={len(hc['overconfident_low_res_escapes'])}) "
        f"ece={cc['ece']:.4f} (base={bc['ece']:.4f}) "
        f"nll={cc['nll']:.4f} "
        f"p50={sp['cand_ms']['p50']:.2f}ms (base={sp['base_ms']['p50']:.2f}ms, x{p50_spd:.2f}) "
        f"low_only={cas['low_only_rate']:.1%} esc={cas['escalation_rate']:.1%} pre_esc={cas['pre_escalation_rate']:.1%}"
    )


def run_cpu_mode(args: argparse.Namespace) -> dict[str, Any]:
    thresholds = _parse_thresholds(args.thresholds)
    sim_rows, sim_profiles = _build_synthetic_cpu_rows()
    sim_student = _SyntheticSimStudent(sim_profiles, args.low_max_pixels, args.high_max_pixels)

    # 既定が「高解像度維持」であることの検証
    default_cascade = VisionCascade(sim_student)
    assert not default_cascade.enabled
    default_cascade.predict_row(sim_rows[0])  # ウォームアップ
    default_cascade.stats["requests"] = 0
    default_cascade.stats["by_stage"].clear()
    base_records = run_predictor_records(default_cascade, sim_rows)

    comparisons: dict[str, Any] = {}
    if args.include_low_only:
        low_only = VisionCascade.opt_in(
            sim_student,
            low_max_pixels=args.low_max_pixels,
            high_max_pixels=args.high_max_pixels,
            min_confidence=0.0,
            min_margin=0.0,
            pre_escalate_fine_text=False,
            skip_if_image_not_larger=False,
        )
        low_recs = run_predictor_records(low_only, sim_rows)
        comparisons["low_only"] = compare_cascade_runs(
            base_records, low_recs, conf_thresholds=thresholds, primary_conf_threshold=args.primary_threshold
        )

    pre_modes = [True, False] if args.also_confidence_only else [not args.no_pre_escalate]
    for pre_flag in pre_modes:
        mode_tag = "hybrid" if pre_flag else "conf_only"
        for t in thresholds:
            cfg = CascadeConfig(
                enabled=True,
                low_max_pixels=args.low_max_pixels,
                high_max_pixels=args.high_max_pixels,
                min_confidence=t,
                min_margin=args.min_margin,
                pre_escalate_fine_text=pre_flag,
            )
            cas = VisionCascade(sim_student, cfg)
            cand_recs = run_predictor_records(cas, sim_rows)
            label = f"{mode_tag}@{t:.2f}"
            comparisons[label] = compare_cascade_runs(
                base_records, cand_recs, conf_thresholds=thresholds, primary_conf_threshold=args.primary_threshold
            )

    audits: list[dict[str, Any]] = []
    for ds_name, ds_path in (("screens-v3-eval", args.screens), ("ui32-eval", args.ui32)):
        if os.path.exists(ds_path):
            audits.append(audit_input_only_routing(_read_jsonl(ds_path, limit=args.limit), ds_name))

    mlx_cpu_check = _verify_mlx_cpu_cache_and_restore(args.low_max_pixels, args.high_max_pixels)

    report = {
        "mode": "cpu",
        "note": "CPU simulation only; no real H2O weights loaded and no GPU used.",
        "default_preserves_high_res": not default_cascade.enabled,
        "input_audits": audits,
        "mlx_cpu_cache_and_restore": mlx_cpu_check,
        "comparisons": comparisons,
    }
    if not args.quiet:
        print("=== Vision Cascade CPU Verification ===")
        print(f"default_preserves_high_res: {report['default_preserves_high_res']}")
        for a in audits:
            print(f"[audit:{a['dataset']}] n={a['n']} pre_escalated={a['pre_escalated']} ({a['pre_escalation_rate']:.1%}) cues={a['cue_counts']} leak_free={a['leak_free_verified']}")
        print(f"[mlx_cpu_cache] {json.dumps(mlx_cpu_check, ensure_ascii=False)}")
        for label, rep in comparisons.items():
            print(_format_summary_line(label, rep))
    return report


def run_gpu_mode(args: argparse.Namespace) -> dict[str, Any]:
    pids = _running_training_pids()
    if pids and not args.allow_concurrent:
        raise RuntimeError(f"train_h2o_student.py が稼働中のため GPU 計測を中止します (pid={pids})。--allow-concurrent で上書き可。")

    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    rows_by_set: dict[str, list[dict[str, Any]]] = {}
    for s in sets:
        if s == "screens":
            rows_by_set[s] = _read_jsonl(args.screens, limit=args.limit)
        elif s == "ui32":
            rows = ui32.load(args.ui32)
            rows_by_set[s] = rows[: args.limit] if args.limit else rows
        else:
            raise ValueError(f"Unknown set: {s!r} (expected screens or ui32)")

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import mlx.core as mx
    from jevdistill.h2o_student import H2OStudent
    from jevdistill.memory import FootprintMeter

    mx.set_cache_limit(int(args.cache_limit_gb * (1 << 30)))
    thresholds = _parse_thresholds(args.thresholds)

    meter = FootprintMeter().start()
    student = H2OStudent(args.model)
    if args.adapter:
        student.load_adapters(args.adapter)
    student.cache_labels = True
    student.configure_cache(256, args.repeat_cache_mib << 20)
    predictor: Any = student
    if args.image_only_adapter:
        if not args.adapter:
            raise ValueError("--image-only-adapter には --adapter が必要です")
        from jevdistill.image_route import ImageRoute

        predictor = ImageRoute(student)

    # 初回 JIT ウォームアップを計測対象から外す
    first_rows = next(iter(rows_by_set.values()), [])
    if first_rows:
        VisionCascade(predictor, enabled=False).predict_row(first_rows[0], use_vision_cache=False)
        student.configure_cache(256, args.repeat_cache_mib << 20)

    results_by_set: dict[str, Any] = {}
    for s, rows in rows_by_set.items():
        student.configure_cache(256, args.repeat_cache_mib << 20)
        base_cas = VisionCascade(predictor, enabled=False)
        base_recs = run_predictor_records(base_cas, rows, use_vision_cache=bool(args.repeat_cache_mib))
        set_cmp: dict[str, Any] = {}

        if args.include_low_only:
            student.configure_cache(256, args.repeat_cache_mib << 20)
            low_cas = VisionCascade.opt_in(
                predictor,
                low_max_pixels=args.low_max_pixels,
                high_max_pixels=args.high_max_pixels,
                min_confidence=0.0,
                min_margin=0.0,
                pre_escalate_fine_text=False,
                skip_if_image_not_larger=False,
            )
            low_recs = run_predictor_records(low_cas, rows, use_vision_cache=bool(args.repeat_cache_mib))
            set_cmp["low_only"] = compare_cascade_runs(
                base_recs, low_recs, conf_thresholds=thresholds, primary_conf_threshold=args.primary_threshold
            )

        pre_modes = [True, False] if args.also_confidence_only else [not args.no_pre_escalate]
        for pre_flag in pre_modes:
            mode_tag = "hybrid" if pre_flag else "conf_only"
            for t in thresholds:
                student.configure_cache(256, args.repeat_cache_mib << 20)
                cfg = CascadeConfig(
                    enabled=True,
                    low_max_pixels=args.low_max_pixels,
                    high_max_pixels=args.high_max_pixels,
                    min_confidence=t,
                    min_margin=args.min_margin,
                    pre_escalate_fine_text=pre_flag,
                )
                cas = VisionCascade(predictor, cfg)
                cand_recs = run_predictor_records(cas, rows, use_vision_cache=bool(args.repeat_cache_mib))
                label = f"{mode_tag}@{t:.2f}"
                set_cmp[label] = compare_cascade_runs(
                    base_recs, cand_recs, conf_thresholds=thresholds, primary_conf_threshold=args.primary_threshold
                )
                if not args.quiet:
                    print(f"[{s}] {_format_summary_line(label, set_cmp[label])}", flush=True)
        results_by_set[s] = set_cmp

    return {
        "mode": "gpu",
        "model": os.path.relpath(args.model, ROOT) if os.path.exists(args.model) else args.model,
        "adapter": args.adapter,
        "low_max_pixels": args.low_max_pixels,
        "high_max_pixels": args.high_max_pixels,
        "repeat_cache_mib": args.repeat_cache_mib,
        "memory": meter.stop(),
        "results": results_by_set,
    }


def run_compare_jsonl(args: argparse.Namespace) -> dict[str, Any]:
    if not args.base_jsonl or not args.cand_jsonl:
        raise ValueError("compare-jsonl モードには --base-jsonl と --cand-jsonl が必要です")
    base_recs = _read_jsonl(args.base_jsonl)
    cand_recs = _read_jsonl(args.cand_jsonl)
    thresholds = _parse_thresholds(args.thresholds)
    rep = compare_cascade_runs(
        base_recs, cand_recs, conf_thresholds=thresholds, primary_conf_threshold=args.primary_threshold
    )
    if not args.quiet:
        print(_format_summary_line("jsonl", rep))
    return {"mode": "compare-jsonl", "comparison": rep}


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.mode == "cpu":
        out_obj = run_cpu_mode(args)
        out_path = args.out
    elif args.mode == "gpu":
        out_obj = run_gpu_mode(args)
        out_path = args.out or str(ROOT / "results" / "vision-cascade-ab.json")
    else:
        out_obj = run_compare_jsonl(args)
        out_path = args.out

    if out_path:
        _assert_allowed_path(out_path)
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out_obj, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
        if not args.quiet:
            print(f"保存: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
