"""A-1（Qwen3.5 Gated DeltaNet ``_invert_unit_lower`` のブロック分割 + custom VJP）の
CPU 整合性・安定性検証（``--mode cpu``）と後日用実機 A/B 計測（``--mode real-ab``）。

.venv-h2o。オフライン。models/ と vendor/ には書かない。

例:
  # CPU のみの整合性・安定性・小規模速度比較（重み不要・GPU 不使用）
  .venv-h2o/bin/python scripts/check_delta_fast.py --mode cpu

  # 後日用: 本番学習 (v3-s4 等) 完了後の実機 GPU A/B 比較
  .venv-h2o/bin/python scripts/check_delta_fast.py --mode real-ab --out results/h2o-delta-fast-ab.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mode", choices=("cpu", "real-ab"), default="cpu")
    ap.add_argument("--repeats", type=int, default=10, help="CPU 計測の反復回数")
    ap.add_argument("--warmup", type=int, default=3, help="CPU 計測のウォームアップ回数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--text-targets",
        default="150,450,620,1000",
        help="real-ab で測る文字問の目標トークン長",
    )
    ap.add_argument(
        "--image-targets",
        default="500,900,1650",
        help="real-ab で測る画像問の目標トークン長",
    )
    ap.add_argument(
        "--include-autograd",
        action="store_true",
        help="real-ab で block_autograd（custom VJP なし）も併せて測る",
    )
    ap.add_argument(
        "--also-no-checkpoint-max",
        type=int,
        default=0,
        help=">0 のとき、このトークン長以下で grad_checkpoint=False の比較も行う",
    )
    ap.add_argument(
        "--abort-gb",
        type=float,
        default=19.0,
        help="real-ab で MLX peak がこれを超えたら残りの重い条件を中止",
    )
    ap.add_argument(
        "--cache-limit-gb",
        type=float,
        default=2.0,
        help="real-ab での MLX キャッシュ上限（GB）",
    )
    ap.add_argument(
        "--allow-concurrent",
        action="store_true",
        help="train_h2o_student.py 稼働中でも real-ab の実行を許可",
    )
    ap.add_argument(
        "--out",
        default="",
        help="結果 JSON の出力先（real-ab で空文字のときは results/h2o-delta-fast-ab.json）",
    )
    return ap


def _running_training_pids() -> list[int]:
    try:
        r = subprocess.run(
            ["pgrep", "-f", "train_h2o_student.py"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []
    if r.returncode != 0:
        return []
    mine = {os.getpid(), os.getppid()}
    pids = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.isdigit() and int(line) not in mine:
            pids.append(int(line))
    return pids


def _diff_metrics(a, b, mx) -> dict[str, float]:
    af = a.astype(mx.float32)
    bf = b.astype(mx.float32)
    d = af - bf
    max_abs = float(mx.max(mx.abs(d)).item()) if d.size > 0 else 0.0
    num = float(mx.sqrt(mx.sum(d * d)).item()) if d.size > 0 else 0.0
    den = float(mx.sqrt(mx.sum(af * af)).item()) if af.size > 0 else 0.0
    rel_l2 = num / max(den, 1e-30)
    return {"max_abs": max_abs, "rel_l2": rel_l2}


def _tree_grad_diff(g0_dict: dict, g1_dict: dict, mx) -> dict[str, float]:
    num = 0.0
    den = 0.0
    mad = 0.0
    for k in g0_dict:
        a = g0_dict[k].astype(mx.float32)
        b = g1_dict[k].astype(mx.float32)
        d = b - a
        num += float(mx.sum(d * d).item())
        den += float(mx.sum(a * a).item())
        if d.size > 0:
            mad = max(mad, float(mx.max(mx.abs(d)).item()))
    return {
        "grad_rel_l2_diff": (num ** 0.5) / max(den ** 0.5, 1e-30),
        "grad_max_abs_diff": mad,
    }


def run_cpu_check(args) -> dict:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    mx.set_default_device(mx.cpu)
    assert mx.default_device() == mx.cpu

    import mlx_vlm.models.qwen3_5.gated_delta as gd
    from mlx_vlm.models.qwen3_5.config import TextConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel
    from mlx_vlm.trainer.peft import LoRALinear

    from jevdistill.delta_fast import (
        fast_delta_context,
        inspect_model_delta_path,
        invert_unit_lower_fast,
        is_fast_delta_enabled,
    )
    from jevdistill.h2o_student import H2OStudent, LORA_KEYS_DEFAULT, _get, _set

    assert not is_fast_delta_enabled(), "import だけで有効化されていてはいけない"
    mx.random.seed(args.seed)

    # 1) _invert_unit_lower 境界・安定性・dtype チェック
    C = 64
    eye64 = mx.eye(C, dtype=mx.float32)
    sl64 = mx.tril(mx.ones((C, C), dtype=mx.float32), -1)
    lower_incl64 = mx.tril(mx.ones((C, C), dtype=mx.float32), 0)

    def make_chunk_T(k_arr, beta_arr, g_arr):
        lcg = mx.cumsum(mx.log(mx.clip(g_arr, 1e-6, 1.0)), axis=-1)
        diff = mx.where(lower_incl64 > 0, lcg[..., :, None] - lcg[..., None, :], -1e30)
        dr = mx.exp(diff)
        kk = k_arr @ mx.swapaxes(k_arr, -1, -2)
        return eye64 + beta_arr[..., :, None] * dr * kk * sl64

    k_norm = mx.random.normal((1, 4, 2, C, 128))
    k_norm = k_norm / mx.sqrt((k_norm * k_norm).sum(axis=-1, keepdims=True) + 1e-6)
    beta_norm = mx.sigmoid(mx.random.normal((1, 4, 2, C)))
    g_norm = mx.clip(mx.sigmoid(mx.random.normal((1, 4, 2, C)) + 2.0), 1e-6, 1.0)
    T_normal = make_chunk_T(k_norm, beta_norm, g_norm)

    k_base = mx.random.normal((1, 2, 1, 1, 128))
    k_corr2 = k_base + 1e-2 * mx.random.normal((1, 2, 1, C, 128))
    k_corr2 = k_corr2 / mx.sqrt((k_corr2 * k_corr2).sum(axis=-1, keepdims=True) + 1e-6)
    T_corr_1e2 = make_chunk_T(
        k_corr2, mx.full((1, 2, 1, C), 0.99), mx.full((1, 2, 1, C), 0.999)
    )

    k_corr4 = k_base + 1e-4 * mx.random.normal((1, 2, 1, C, 128))
    k_corr4 = k_corr4 / mx.sqrt((k_corr4 * k_corr4).sum(axis=-1, keepdims=True) + 1e-6)
    T_corr_1e4 = make_chunk_T(
        k_corr4, mx.full((1, 2, 1, C), 0.99), mx.full((1, 2, 1, C), 0.999)
    )

    T_identical = mx.broadcast_to(eye64 + sl64, (1, 1, 1, C, C))
    idx = mx.arange(C)
    T_alt = mx.broadcast_to(
        eye64 + ((-1.0) ** (idx[:, None] - idx[None, :])).astype(mx.float32) * sl64,
        (1, 1, 1, C, C),
    )
    T_decay_min = make_chunk_T(
        k_norm[:, :2, :1],
        mx.full((1, 2, 1, C), 0.9),
        mx.full((1, 2, 1, C), 1e-6),
    )
    T_zero_beta = make_chunk_T(
        k_norm[:, :2, :1],
        mx.zeros((1, 2, 1, C), dtype=mx.float32),
        g_norm[:, :2, :1],
    )
    T_const_neg = mx.broadcast_to(
        eye64 + mx.tril(mx.full((C, C), -0.2, dtype=mx.float32), -1), (1, 1, 1, C, C)
    )

    inv_cases = []
    all_passed = True
    regimes = [
        ("normal", T_normal, 1e-5, 1e-4),
        ("correlated_1e-2", T_corr_1e2, 1e-4, 5e-4),
        ("correlated_1e-4", T_corr_1e4, 1e-4, 5e-4),
        ("identical_keys", T_identical, 1e-6, 1e-4),
        ("alternating", T_alt, 1e-6, 1e-4),
        ("decay_1e-6", T_decay_min, 1e-6, 1e-5),
        ("zero_beta", T_zero_beta, 1e-6, 1e-5),
        ("const_-0.2_cond5e4", T_const_neg, 1e-5, 1e-4),
    ]
    for name, Tmat, fwd_tol, grad_tol in regimes:
        mx.eval(Tmat)
        W = mx.random.normal(Tmat.shape, dtype=mx.float32)
        y_orig = gd._invert_unit_lower(Tmat, C)
        y_auto = invert_unit_lower_fast(Tmat, C, use_custom_vjp=False)
        y_vjp = invert_unit_lower_fast(Tmat, C, use_custom_vjp=True)
        g_orig = mx.grad(lambda x: (gd._invert_unit_lower(x, C) * W).sum())(Tmat)
        g_auto = mx.grad(
            lambda x: (invert_unit_lower_fast(x, C, use_custom_vjp=False) * W).sum()
        )(Tmat)
        g_vjp = mx.grad(
            lambda x: (invert_unit_lower_fast(x, C, use_custom_vjp=True) * W).sum()
        )(Tmat)
        gt64 = mx.linalg.tri_inv(Tmat.astype(mx.float64), upper=False)
        mx.eval(y_orig, y_auto, y_vjp, g_orig, g_auto, g_vjp, gt64)

        fwd_m = _diff_metrics(y_orig, y_vjp, mx)
        grad_m = _diff_metrics(g_orig, g_vjp, mx)
        vs_gt_orig = _diff_metrics(gt64, y_orig.astype(mx.float64), mx)
        vs_gt_vjp = _diff_metrics(gt64, y_vjp.astype(mx.float64), mx)
        finite = bool(
            mx.all(mx.isfinite(y_vjp)).item() and mx.all(mx.isfinite(g_vjp)).item()
        )
        ok = (
            finite
            and fwd_m["rel_l2"] <= fwd_tol
            and grad_m["rel_l2"] <= grad_tol
        )
        all_passed = all_passed and ok
        inv_cases.append(
            {
                "name": name,
                "fwd_vs_orig": fwd_m,
                "grad_vs_orig": grad_m,
                "orig_vs_fp64_rel": vs_gt_orig["rel_l2"],
                "fast_vs_fp64_rel": vs_gt_vjp["rel_l2"],
                "finite": finite,
                "passed": ok,
            }
        )

    # 境界サイズ C と dtype チェック
    boundary_cases = []
    for c_size in (1, 2, 3, 7, 15, 16, 17, 32, 63, 64, 65):
        T_b = mx.eye(c_size, dtype=mx.float32) + mx.tril(
            mx.random.normal((2, c_size, c_size)) * 0.15, -1
        )
        W_b = mx.random.normal((2, c_size, c_size), dtype=mx.float32)
        y0 = gd._invert_unit_lower(T_b, c_size)
        y1 = invert_unit_lower_fast(T_b, c_size, use_custom_vjp=True)
        g0 = mx.grad(lambda x: (gd._invert_unit_lower(x, c_size) * W_b).sum())(T_b)
        g1 = mx.grad(
            lambda x: (invert_unit_lower_fast(x, c_size, use_custom_vjp=True) * W_b).sum()
        )(T_b)
        mx.eval(y0, y1, g0, g1)
        fm = _diff_metrics(y0, y1, mx)
        gm = _diff_metrics(g0, g1, mx)
        ok = fm["max_abs"] <= 1e-5 and gm["max_abs"] <= 5e-5
        all_passed = all_passed and ok
        boundary_cases.append({"C": c_size, "fwd": fm, "grad": gm, "passed": ok})

    dtype_cases = []
    for dt_name, dt in (
        ("bfloat16", mx.bfloat16),
        ("float16", mx.float16),
        ("float32", mx.float32),
    ):
        T_d = (
            mx.eye(17, dtype=mx.float32)
            + mx.tril(mx.random.normal((2, 17, 17)) * 0.1, -1)
        ).astype(dt)
        W_d = mx.random.normal((2, 17, 17), dtype=mx.float32)
        y0 = gd._invert_unit_lower(T_d, 17)
        y1 = invert_unit_lower_fast(T_d, 17, use_custom_vjp=True)
        g0 = mx.grad(lambda x: (gd._invert_unit_lower(x, 17) * W_d).sum())(T_d)
        g1 = mx.grad(
            lambda x: (invert_unit_lower_fast(x, 17, use_custom_vjp=True) * W_d).sum()
        )(T_d)
        mx.eval(y0, y1, g0, g1)
        fm = _diff_metrics(y0, y1, mx)
        gm = _diff_metrics(g0, g1, mx)
        ok = (
            y0.dtype == y1.dtype == mx.float32
            and g0.dtype == g1.dtype == dt
            and fm["max_abs"] <= 1e-5
            and gm["max_abs"] <= 5e-3
        )
        all_passed = all_passed and ok
        dtype_cases.append(
            {
                "dtype": dt_name,
                "out_dtype_match": str(y1.dtype),
                "grad_dtype_match": str(g1.dtype),
                "fwd": fm,
                "grad": gm,
                "passed": ok,
            }
        )

    # 2) gated_delta_chunked（T=37, 64, 131 と B=3 パディングマスク）
    chunked_cases = []
    for label, B_c, T_c, use_mask in (
        ("T37_B1", 1, 37, False),
        ("T64_B1", 1, 64, False),
        ("T131_B1", 1, 131, False),
        ("T100_B3_masked", 3, 100, True),
    ):
        Hk_c, Hv_c, D_c = 4, 8, 64
        q_c = (mx.random.normal((B_c, T_c, Hk_c, D_c)) * 0.2).astype(mx.bfloat16)
        k_c = (mx.random.normal((B_c, T_c, Hk_c, D_c)) * 0.2).astype(mx.bfloat16)
        v_c = (mx.random.normal((B_c, T_c, Hv_c, D_c)) * 0.2).astype(mx.bfloat16)
        g_c = mx.clip(mx.sigmoid(mx.random.normal((B_c, T_c, Hv_c)) + 2.0), 1e-4, 1.0)
        b_c = mx.sigmoid(mx.random.normal((B_c, T_c, Hv_c))).astype(mx.bfloat16)
        s_c = mx.random.normal((B_c, Hv_c, D_c, D_c), dtype=mx.float32) * 0.05
        if use_mask:
            t_idx = mx.arange(T_c)[None, :]
            # 左パディング + 右パディングを混在させてバッチ化を模擬
            mask_c = mx.concatenate(
                [
                    t_idx >= 19,
                    t_idx < 73,
                    (t_idx >= 5) & (t_idx < 90),
                ],
                axis=0,
            )
        else:
            mask_c = None
        wy = mx.random.normal((B_c, T_c, Hv_c, D_c), dtype=mx.float32)
        ws = mx.random.normal((B_c, Hv_c, D_c, D_c), dtype=mx.float32)
        mx.eval(q_c, k_c, v_c, g_c, b_c, s_c, wy, ws)

        def chunk_loss(qq, kk, vv, gg, bb, ss):
            yy, sout = gd.gated_delta_chunked(qq, kk, vv, gg, bb, ss, mask=mask_c)
            return (yy.astype(mx.float32) * wy).sum() + (sout * ws).sum()

        vg_c = mx.value_and_grad(chunk_loss, argnums=(0, 1, 2, 3, 4, 5))
        with fast_delta_context(enabled=False):
            y0, s0 = gd.gated_delta_chunked(q_c, k_c, v_c, g_c, b_c, s_c, mask=mask_c)
            v0, gr0 = vg_c(q_c, k_c, v_c, g_c, b_c, s_c)
            mx.eval(y0, s0, v0, gr0)
        with fast_delta_context(enabled=True, use_custom_vjp=True):
            y1, s1 = gd.gated_delta_chunked(q_c, k_c, v_c, g_c, b_c, s_c, mask=mask_c)
            v1, gr1 = vg_c(q_c, k_c, v_c, g_c, b_c, s_c)
            mx.eval(y1, s1, v1, gr1)
        assert not is_fast_delta_enabled()

        ym = _diff_metrics(y0, y1, mx)
        sm = _diff_metrics(s0, s1, mx)
        gm = {
            nm: _diff_metrics(a, b, mx)
            for nm, a, b in zip(("dq", "dk", "dv", "dg", "db", "dstate"), gr0, gr1)
        }
        ok = (
            ym["rel_l2"] <= 1e-4
            and sm["rel_l2"] <= 1e-5
            and all(m["rel_l2"] <= 1e-3 for m in gm.values())
        )
        all_passed = all_passed and ok
        chunked_cases.append(
            {"name": label, "y": ym, "state": sm, "grads": gm, "passed": ok}
        )

    # 3) ミニ Qwen3.5 (config.json 縮小 4 層 + 全 LoRA)
    cfg_path = os.path.join(ROOT, "models", "h2o-lightning-4b-8bit", "config.json")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)["text_config"]
    small = dict(
        cfg,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        vocab_size=128,
    )
    rp = dict(small.get("rope_parameters") or {})
    if rp:
        rp["mrope_section"] = [1, 1, 0]
        small["rope_parameters"] = rp
    small.pop("quantization", None)

    lm = LanguageModel(TextConfig.from_dict(small))
    lm.freeze()
    for blk in lm.model.layers:
        for key in LORA_KEYS_DEFAULT:
            lin = _get(blk, key)
            if lin is not None and isinstance(lin, nn.Linear):
                lora = LoRALinear.from_base(lin, r=4, scale=2.0)
                lora.lora_b = mx.random.normal(lora.lora_b.shape) * 0.05
                _set(blk, key, lora)
    lm.train()
    mx.eval(lm.parameters())
    st_mini = SimpleNamespace(lm=lm, model=lm)
    diag = inspect_model_delta_path(st_mini)

    mini_cases = []
    for use_ckpt in (False, True):
        S_m = 131
        emb = mx.random.normal((1, S_m, 64))
        pos = mx.broadcast_to(mx.arange(S_m)[None, None], (3, 1, S_m))
        ids = mx.zeros((1, S_m), dtype=mx.int32)
        mx.eval(emb, pos, ids)

        def mini_loss():
            if use_ckpt:
                h = H2OStudent._forward_checkpointed(st_mini, emb, pos)
            else:
                h = lm.model(ids, inputs_embeds=emb, cache=None, position_ids=pos)
            return h[0, -1].astype(mx.float32).sum()

        vg_m = nn.value_and_grad(lm, mini_loss)
        with fast_delta_context(enabled=False):
            v0, g0 = vg_m()
            mx.eval(v0, g0)
        with fast_delta_context(enabled=True, use_custom_vjp=True):
            v1, g1 = vg_m()
            mx.eval(v1, g1)
        assert not is_fast_delta_enabled()
        gm = _tree_grad_diff(dict(tree_flatten(g0)), dict(tree_flatten(g1)), mx)
        ldiff = abs(float(v0.item()) - float(v1.item()))
        ok = ldiff <= 1e-4 and gm["grad_rel_l2_diff"] <= 1e-4
        all_passed = all_passed and ok
        mini_cases.append(
            {
                "seq_len": S_m,
                "grad_checkpoint": use_ckpt,
                "loss_abs_diff": ldiff,
                **gm,
                "passed": ok,
            }
        )

    # 4) CPU 小規模ベンチマーク（明確に device="cpu" と区別して記録）
    def bench_fn(fn):
        for _ in range(args.warmup):
            res = fn()
            mx.eval(res)
        times = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            res = fn()
            mx.eval(res)
            times.append((time.perf_counter() - t0) * 1000.0)
        return {
            "median_ms": round(statistics.median(times), 3),
            "min_ms": round(min(times), 3),
            "max_ms": round(max(times), 3),
        }

    T_iso = mx.eye(64, dtype=mx.float32) + mx.tril(
        mx.random.normal((1, 8, 8, 64, 64)) * 0.1, -1
    )
    W_iso = mx.random.normal((1, 8, 8, 64, 64), dtype=mx.float32)
    mx.eval(T_iso, W_iso)
    iso_timings = {}
    for label, fn in (
        ("orig_63loop", lambda: mx.value_and_grad(lambda x: (gd._invert_unit_lower(x, 64) * W_iso).sum())(T_iso)),
        ("block_autograd", lambda: mx.value_and_grad(lambda x: (invert_unit_lower_fast(x, 64, use_custom_vjp=False) * W_iso).sum())(T_iso)),
        ("block_custom_vjp", lambda: mx.value_and_grad(lambda x: (invert_unit_lower_fast(x, 64, use_custom_vjp=True) * W_iso).sum())(T_iso)),
    ):
        iso_timings[label] = bench_fn(fn)

    B_b, T_b, Hk_b, Hv_b, D_b = 1, 512, 4, 8, 64
    qb = (mx.random.normal((B_b, T_b, Hk_b, D_b)) * 0.1).astype(mx.bfloat16)
    kb = (mx.random.normal((B_b, T_b, Hk_b, D_b)) * 0.1).astype(mx.bfloat16)
    vb = (mx.random.normal((B_b, T_b, Hv_b, D_b)) * 0.1).astype(mx.bfloat16)
    gb = mx.clip(mx.sigmoid(mx.random.normal((B_b, T_b, Hv_b)) + 2.0), 1e-4, 1.0)
    bb = mx.sigmoid(mx.random.normal((B_b, T_b, Hv_b))).astype(mx.bfloat16)
    sb = mx.zeros((B_b, Hv_b, D_b, D_b), dtype=mx.float32)
    mx.eval(qb, kb, vb, gb, bb, sb)

    def chunk_bench_loss(qq, kk, vv, g_in, b_in):
        yy, ss = gd.gated_delta_chunked(qq, kk, vv, g_in, b_in, sb)
        return yy.astype(mx.float32).sum() + ss.sum() * 0.01

    vg_chunk_bench = mx.value_and_grad(chunk_bench_loss, argnums=(0, 1, 2, 3, 4))
    chunk_timings = {}
    for label, ctx_kw in (
        ("orig_63loop", {"enabled": False}),
        ("block_autograd", {"enabled": True, "use_custom_vjp": False}),
        ("block_custom_vjp", {"enabled": True, "use_custom_vjp": True}),
    ):
        with fast_delta_context(**ctx_kw):
            chunk_timings[label] = bench_fn(lambda: vg_chunk_bench(qb, kb, vb, gb, bb))

    emb_b = mx.random.normal((1, 131, 64))
    pos_b = mx.broadcast_to(mx.arange(131)[None, None], (3, 1, 131))
    ids_b = mx.zeros((1, 131), dtype=mx.int32)
    mx.eval(emb_b, pos_b, ids_b)
    mini_timings = {}
    for ck in (False, True):
        def mini_bench_loss():
            if ck:
                h = H2OStudent._forward_checkpointed(st_mini, emb_b, pos_b)
            else:
                h = lm.model(ids_b, inputs_embeds=emb_b, cache=None, position_ids=pos_b)
            return h[0, -1].astype(mx.float32).sum()

        vg_mb = nn.value_and_grad(lm, mini_bench_loss)
        row = {}
        for label, ctx_kw in (
            ("orig_63loop", {"enabled": False}),
            ("block_custom_vjp", {"enabled": True, "use_custom_vjp": True}),
        ):
            with fast_delta_context(**ctx_kw):
                row[label] = bench_fn(vg_mb)
        row["speedup"] = round(
            row["orig_63loop"]["median_ms"]
            / max(row["block_custom_vjp"]["median_ms"], 1e-9),
            3,
        )
        mini_timings[f"ckpt_{ck}"] = row

    iso_timings["speedup_custom_vjp"] = round(
        iso_timings["orig_63loop"]["median_ms"]
        / max(iso_timings["block_custom_vjp"]["median_ms"], 1e-9),
        3,
    )
    iso_timings["speedup_autograd"] = round(
        iso_timings["orig_63loop"]["median_ms"]
        / max(iso_timings["block_autograd"]["median_ms"], 1e-9),
        3,
    )
    chunk_timings["speedup_custom_vjp"] = round(
        chunk_timings["orig_63loop"]["median_ms"]
        / max(chunk_timings["block_custom_vjp"]["median_ms"], 1e-9),
        3,
    )
    chunk_timings["speedup_autograd"] = round(
        chunk_timings["orig_63loop"]["median_ms"]
        / max(chunk_timings["block_autograd"]["median_ms"], 1e-9),
        3,
    )

    return {
        "mode": "cpu",
        "device": str(mx.default_device()),
        "all_passed": all_passed,
        "mini_model_diagnosis": diag,
        "invert_regimes": inv_cases,
        "invert_boundaries": boundary_cases,
        "invert_dtypes": dtype_cases,
        "gated_delta_chunked": chunked_cases,
        "mini_qwen3_5": mini_cases,
        "cpu_timings_ms": {
            "repeats": args.repeats,
            "warmup": args.warmup,
            "invert_unit_lower_1x8x8x64x64": iso_timings,
            "gated_delta_chunked_T512_Hv8_D64": chunk_timings,
            "mini_qwen3_5_4layers_S131": mini_timings,
        },
    }


def _read_jsonl(path: str, limit: int | None = None) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


def _pick_by_tokens(st, rows: list[dict], targets: list[int], step: int) -> list[dict]:
    out, seen = [], set()
    for t in targets:
        best = None
        for r in rows[::step]:
            if r["id"] in seen:
                continue
            n = st.prepare(r)["n_tokens"]
            if best is None or abs(n - t) < abs(best[0] - t):
                best = (n, r)
            if abs(n - t) <= max(6, t // 50):
                break
        if best is not None:
            seen.add(best[1]["id"])
            out.append(best[1])
    return out


def run_real_ab(args) -> dict:
    if not args.allow_concurrent:
        pids = _running_training_pids()
        if pids:
            sys.exit(
                f"train_h2o_student.py が稼働中（PID={pids}）のため GPU 競合を避けて中止。完了後に実行する"
            )

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten

    from jevdistill.delta_fast import (
        fast_delta_context,
        inspect_model_delta_path,
        is_fast_delta_enabled,
    )
    from jevdistill.h2o_student import H2OStudent, distill_loss
    from jevdistill.memory import FootprintMeter

    mx.set_cache_limit(int(args.cache_limit_gb * (1 << 30)))
    st = H2OStudent()
    st.add_lora(rank=16, scale=2.0)
    mx.random.seed(args.seed)
    upd = [
        (k, mx.random.normal(v.shape, scale=0.02).astype(v.dtype))
        for k, v in tree_flatten(st.model.trainable_parameters())
        if "lora_b" in k or k.endswith(".B")
    ]
    st.model.update(tree_unflatten(upd))
    mx.eval(st.model.trainable_parameters())

    lic = json.load(open(os.path.join(ROOT, "licenses.json"), encoding="utf-8"))[
        "sources"
    ]
    text_rows = [
        r
        for r in _read_jsonl(os.path.join(ROOT, "data", "v2", "train.jsonl"))
        if r.get("target") is not None
        and (lic.get(r.get("source")) or {}).get("tier") == "ok"
    ]
    img_rows = _read_jsonl(os.path.join(ROOT, "data", "screens-v3", "train.jsonl"))

    text_targets = [int(x) for x in args.text_targets.split(",") if x.strip()]
    image_targets = [int(x) for x in args.image_targets.split(",") if x.strip()]
    cases = [("text", r) for r in _pick_by_tokens(st, text_rows, text_targets, 5)]
    cases += [
        ("image", dict(r, ref=[0.5] * len(r["gold"])))
        for r in _pick_by_tokens(st, img_rows, image_targets, 1)
    ]
    cases.sort(key=lambda kc: st.prepare(kc[1])["n_tokens"])

    weights = {
        "text": {"w_teacher": 1.0, "w_gold": 0.1, "w_ref": 0.0},
        "image": {"w_teacher": 0.0, "w_gold": 1.0, "w_ref": 0.5},
    }
    holder = {}

    def loss_fn():
        p = holder["prep"]
        z = st.label_logits(p, use_vision_cache=True)
        return distill_loss(z, p, **holder["w"])[0]

    vg = nn.value_and_grad(st.model, loss_fn)

    def measure(prep, kind: str, *, grad_ckpt: bool, ctx_kw: dict):
        st.model.train()
        st.grad_checkpoint = grad_ckpt
        st.grad_checkpoint_skip_text_tokens = 0
        holder["prep"], holder["w"] = prep, weights[kind]
        if prep["pixel_values"] is not None:
            st._image_features(prep)
        mx.eval(st.model.trainable_parameters())
        mx.clear_cache()
        mx.reset_peak_memory()
        meter = FootprintMeter().start()
        with fast_delta_context(**ctx_kw):
            t0 = time.perf_counter()
            loss, g = vg()
            mx.eval(loss, g)
            dt = time.perf_counter() - t0
        mem = meter.stop()
        return (
            float(loss.item()),
            dict(tree_flatten(g)),
            {
                "grad_checkpoint": grad_ckpt,
                "s": round(dt, 3),
                "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 2),
                "footprint_gb": mem.get("phys_footprint_peak_gb"),
            },
        )

    st.model.train()
    diagnosis_train = inspect_model_delta_path(st)
    out_cases = []
    aborted = None
    variants = [("block_custom_vjp", {"enabled": True, "use_custom_vjp": True})]
    if args.include_autograd:
        variants.append(("block_autograd", {"enabled": True, "use_custom_vjp": False}))

    for kind, row in cases:
        prep = st.prepare(row)
        n_tok = prep["n_tokens"]
        ckpt_modes = [True]
        if args.also_no_checkpoint_max > 0 and n_tok <= args.also_no_checkpoint_max:
            ckpt_modes.append(False)

        for use_ckpt in ckpt_modes:
            rec = {
                "kind": kind,
                "id": row["id"],
                "n_tokens": n_tok,
                "grad_checkpoint": use_ckpt,
            }
            if aborted:
                rec["skipped"] = aborted
                out_cases.append(rec)
                continue

            l0, g0, m0 = measure(
                prep, kind, grad_ckpt=use_ckpt, ctx_kw={"enabled": False}
            )
            rec["baseline"] = {"loss": l0, **m0}
            rec["candidates"] = {}
            peak_seen = m0["mlx_peak_gb"]

            for vname, ctx_kw in variants:
                l1, g1, m1 = measure(
                    prep, kind, grad_ckpt=use_ckpt, ctx_kw=ctx_kw
                )
                gdiff = _tree_grad_diff(g0, g1, mx)
                rec["candidates"][vname] = {
                    "loss": l1,
                    **m1,
                    "speedup": round(m0["s"] / max(m1["s"], 1e-9), 3),
                    "loss_abs_diff": abs(l1 - l0),
                    **gdiff,
                }
                peak_seen = max(peak_seen, m1["mlx_peak_gb"])
                del g1

            del g0
            out_cases.append(rec)
            print("A-1 AB:", json.dumps(rec, ensure_ascii=False), flush=True)
            if peak_seen > args.abort_gb:
                aborted = f"直前の peak が {args.abort_gb}GB を超えたため中止"

    # model.eval() 推論パスが不変であることを 1 問で確認
    eval_check = {"tested": False}
    if cases:
        st.model.eval()
        prep0 = st.prepare(cases[0][1])
        with fast_delta_context(enabled=False):
            p0 = st.predict(prep0, use_vision_cache=True)
        with fast_delta_context(enabled=True, use_custom_vjp=True):
            p1 = st.predict(prep0, use_vision_cache=True)
        eval_check = {
            "tested": True,
            "max_prob_abs_diff": max(abs(a - b) for a, b in zip(p0, p1)),
        }

    st.grad_checkpoint = False
    assert not is_fast_delta_enabled(), "コンテキスト脱出後に復元されていない"
    return {
        "mode": "real-ab",
        "device": str(mx.default_device()),
        "abort_gb": args.abort_gb,
        "cache_limit_gb": args.cache_limit_gb,
        "diagnosis_train": diagnosis_train,
        "eval_parity": eval_check,
        "cases": out_cases,
    }


def main():
    ap = build_parser()
    args = ap.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        ap.error("--repeats は 1 以上、--warmup は 0 以上")

    if args.mode == "cpu":
        res = run_cpu_check(args)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        if args.out:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=1)
        if not res["all_passed"]:
            sys.exit(1)
        return

    out_path = args.out or os.path.join(ROOT, "results", "h2o-delta-fast-ab.json")
    res = run_real_ab(args)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("保存:", out_path)


if __name__ == "__main__":
    main()
