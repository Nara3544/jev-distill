"""A-2（短文マイクロバッチ化）の検証スクリプト（既定は安全な CPU 小規模テスト）。

- `--mode cpu`（既定）: 実モデルの重み・GPU を一切使わず、手元 config を小さくした 4 層 Qwen3.5 を CPU で動かし、
  逐次 vs 一括の出力・損失・勾配一致、混在ステップ（短文 + 長文 + 画像）、境界条件、Metal カーネル未呼出を検証する。
  本番学習（v3-s4 など）が稼働中でも安全に実行できる。
- `--mode gpu`: 本番と同じ 8bit H2O 生徒・実教材で A（逐次）対 B（短文マイクロバッチ）の速度・メモリ・勾配一致を測る。
  GPU 競合を防ぐため train_h2o_student.py 稼働中は起動を拒否する。必ず v3-s4 完了後に実行すること。

例:
  .venv-h2o/bin/python scripts/check_text_batch.py --mode cpu
  .venv-h2o/bin/python scripts/check_text_batch.py --mode gpu --batch-sizes 2,4 --out results/h2o-text-batch-ab.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("cpu", "gpu"), default="cpu",
                    help="cpu: 重みなし小規模 CPU 検証（既定）／ gpu: 実機 A/B（train_h2o_student 停止後に使用）")
    ap.add_argument("--batch-sizes", default="2,4", help="比較する --text-batch-size 候補（カンマ区切り）")
    ap.add_argument("--max-tokens", type=int, default=256, help="短文マイクロバッチの対象上限トークン数")
    ap.add_argument("--max-padded-tokens", type=int, default=1024, help="1 マイクロバッチの (B * S_pad) 上限")
    ap.add_argument("--max-pad-ratio", type=float, default=1.5, help="1 マイクロバッチの (B * S_pad) / 実トークン上限")
    ap.add_argument("--steps", type=int, default=5, help="GPU A/B で計測するステップ数")
    ap.add_argument("--warmup-steps", type=int, default=1, help="GPU A/B でウォームアップとして時間集計から外すステップ数")
    ap.add_argument("--grad-accum", type=int, default=8, help="1 ステップの蓄積問題数")
    ap.add_argument("--sources", default="aqua,cmexam,commonsenseqa,mathqa,medmcqa,qasc,winogrande",
                    help="GPU A/B で teacher に使う元データ（カンマ区切り）")
    ap.add_argument("--skip-text-tokens", type=int, default=0,
                    help="A-3 併用検証用の --grad-checkpoint-skip-text-tokens（0 で全層再計算）")
    ap.add_argument("--abort-gb", type=float, default=19.0, help="MLX peak がこれを超えたら残りの重い候補を中止")
    ap.add_argument("--cache-limit-gb", type=float, default=2.0, help="MLX キャッシュ上限（GB）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="結果 JSON の保存先（空なら cpu は標準出力のみ、gpu は results/h2o-text-batch-ab.json）")
    ap.add_argument("--allow-concurrent", action="store_true",
                    help="train_h2o_student.py 稼働中でも GPU 実行を許可（通常は禁止）")
    return ap


def _running_training_pids() -> list[int]:
    try:
        r = subprocess.run(["pgrep", "-f", "train_h2o_student.py"], capture_output=True, text=True, check=False)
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


def _grad_diff_stats(g0_flat: dict, g1_flat: dict) -> tuple[float, float]:
    import mlx.core as mx

    if set(g0_flat) != set(g1_flat):
        missing = sorted(set(g0_flat) ^ set(g1_flat))
        raise AssertionError(f"Gradient keys mismatch: {missing[:5]}")
    num = 0.0
    den = 0.0
    mad = 0.0
    for k in g0_flat:
        a = g0_flat[k].astype(mx.float32)
        b = g1_flat[k].astype(mx.float32)
        d = b - a
        num += float(mx.sum(d * d).item())
        den += float(mx.sum(a * a).item())
        mad = max(mad, float(mx.max(mx.abs(d)).item()))
    rel = (num ** 0.5) / max(den ** 0.5, 1e-30)
    return rel, mad


def build_small_cpu_student(
    *,
    dtype_str: str = "float32",
    grad_checkpoint: bool = True,
    skip_text_tokens: int = 0,
    seed: int = 7,
):
    """手元 config.json の縮小版（4 層 Qwen3.5、重み読み込みなし）で CPU 用生徒モデルを作る。"""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.base import InputEmbeddingsFeatures
    from mlx_vlm.models.qwen3_5.config import TextConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel
    from mlx_vlm.trainer.peft import LoRALinear

    from jevdistill.h2o_student import H2OStudent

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
        dtype=dtype_str,
    )
    rp = dict(small.get("rope_parameters") or {})
    if rp:
        rp["mrope_section"] = [1, 1, 0]
        small["rope_parameters"] = rp
    small.pop("quantization", None)

    mx.random.seed(seed)
    lm = LanguageModel(TextConfig.from_dict(small))
    if dtype_str == "bfloat16":
        lm.apply(lambda x: x.astype(mx.bfloat16) if x.dtype == mx.float32 else x)
    lm.freeze()

    # 3 種すべての学習対象（MLP / DeltaNet / Full Attention）に LoRA を載せて勾配を検証する
    lm.model.layers[0].mlp.down_proj = LoRALinear.from_base(lm.model.layers[0].mlp.down_proj, r=4, scale=2.0)
    lm.model.layers[1].linear_attn.in_proj_qkv = LoRALinear.from_base(
        lm.model.layers[1].linear_attn.in_proj_qkv, r=4, scale=2.0
    )
    lm.model.layers[2].linear_attn.out_proj = LoRALinear.from_base(
        lm.model.layers[2].linear_attn.out_proj, r=4, scale=2.0
    )
    lm.model.layers[3].self_attn.q_proj = LoRALinear.from_base(lm.model.layers[3].self_attn.q_proj, r=4, scale=2.0)
    lm.model.layers[3].self_attn.o_proj = LoRALinear.from_base(lm.model.layers[3].self_attn.o_proj, r=4, scale=2.0)

    lora_modules = (
        lm.model.layers[0].mlp.down_proj,
        lm.model.layers[1].linear_attn.in_proj_qkv,
        lm.model.layers[2].linear_attn.out_proj,
        lm.model.layers[3].self_attn.q_proj,
        lm.model.layers[3].self_attn.o_proj,
    )
    for mod in lora_modules:
        mod.lora_b = mx.random.normal(mod.lora_b.shape).astype(mod.lora_b.dtype) * 0.1

    # CPU 環境でも import 時の mx.metal.is_available() で fused_apply=True になるため明示的に無効化する
    for layer in lm.model.layers:
        if not layer.is_linear:
            layer.self_attn.rotary_emb.fused_apply = False

    class _SmallWrapper(nn.Module):
        def __init__(self, language_model):
            super().__init__()
            self.language_model = language_model

        def get_input_embeddings(self, input_ids, pixel_values=None, **kw):
            emb = self.language_model.model.embed_tokens(input_ids)
            if pixel_values is not None and kw.get("cached_image_features") is not None:
                feat = kw["cached_image_features"]
                offset = mx.mean(feat).astype(emb.dtype) * 0.01
                emb = mx.concatenate([emb[:, :1, :] + offset, emb[:, 1:, :]], axis=1)
            pos = mx.broadcast_to(mx.arange(input_ids.shape[1], dtype=mx.int32)[None, None], (3, 1, input_ids.shape[1]))
            return InputEmbeddingsFeatures(inputs_embeds=emb, position_ids=pos)

    model = _SmallWrapper(lm)
    model.train()

    st = object.__new__(H2OStudent)
    st.model = model
    st.lm = lm
    st.embed = lm.model.embed_tokens
    st.tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1)
    st.cache_labels = False
    st._labels = {}
    st._label_weights = None
    st.profile = None
    st.grad_checkpoint = grad_checkpoint
    st.grad_checkpoint_skip_text_tokens = skip_text_tokens
    st._image_features = lambda prep: mx.ones((1, 4), dtype=mx.float32) * 0.25
    mx.eval(model.trainable_parameters())
    return st


def _make_synth_prep(
    *,
    length: int,
    seed: int,
    n_opts: int = 4,
    typ: str = "choice",
    kind: str = "teacher",
    with_image: bool = False,
):
    import mlx.core as mx

    # 選択肢ラベル ID は本文トークン（10..115）と区別しつつ vocab=128 未満に収める
    ids = [10 + ((seed * 17 + i * 13) % 100) for i in range(length)]
    label_ids = tuple(116 + j for j in range(n_opts))
    temp = 1.0 if with_image else (0.8 if typ == "noul" else 0.75)

    # 決定的なターゲット分布
    raw = [((seed + j * 3) % 7) + 1.0 for j in range(n_opts)]
    s = sum(raw)
    dist = [x / s for x in raw]
    gold = [1.0 if j == (seed % n_opts) else 0.0 for j in range(n_opts)]

    prep = {
        "ids": ids,
        "pixel_values": mx.zeros((1, 4), dtype=mx.float32) if with_image else None,
        "grid": mx.array([[1, 2, 2]], dtype=mx.int32) if with_image else None,
        "image_key": f"img-{seed}".encode() if with_image else None,
        "label_key": label_ids,
        "label_tok": mx.array(list(label_ids), dtype=mx.int32),
        "names": [f"o{j}" for j in range(n_opts)],
        "type": typ,
        "T": temp,
        "perm": list(range(n_opts)),
        "target": dist if kind == "teacher" else None,
        "gold": gold if kind in ("teacher", "image") else None,
        "ref": dist if kind in ("replay", "image") else None,
        "n_tokens": length,
    }
    return kind, prep


def run_cpu_check(args) -> dict:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map

    from jevdistill.h2o_student import distill_loss
    from jevdistill.text_batch import (
        TextBatchConfig,
        TextBatchRunner,
        batch_label_logits,
        pack_short_text_batches,
        partition_step_items,
    )

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    # mlx_vlm.models.qwen3_5.gated_delta は import 時にカーネル定義を作るため、先に import してから実行時ガードを張る
    from mlx_vlm.models.qwen3_5 import gated_delta as _gd
    from mlx_vlm.models.qwen3_5 import language as _qwen_lang  # noqa: F401

    metal_calls = 0
    orig_metal_kernel = mx.fast.metal_kernel
    gd_kernel_attrs = (
        "_gated_delta_kernel",
        "_gated_delta_kernel_masked",
        "_gated_delta_kernel_vec",
        "_gated_delta_kernel_vec_masked",
        "_gated_delta_kernel_packed",
        "_gated_delta_with_states_kernel",
        "_gated_delta_with_states_kernel_masked",
    )
    orig_gd_kernels = {attr: getattr(_gd, attr, None) for attr in gd_kernel_attrs}

    def guarded_metal_kernel(*mk_args, **mk_kwargs):
        nonlocal metal_calls
        metal_calls += 1
        raise AssertionError("CPU 検証中に mx.fast.metal_kernel が呼ばれた")

    def guarded_gd_call(*_a, **_kw):
        nonlocal metal_calls
        metal_calls += 1
        raise AssertionError("CPU 検証中に prebuilt Metal kernel が呼ばれた")

    mx.fast.metal_kernel = guarded_metal_kernel
    for attr in gd_kernel_attrs:
        if orig_gd_kernels[attr] is not None:
            setattr(_gd, attr, guarded_gd_call)
    try:
        weights = {
            "teacher": {"w_teacher": 1.0, "w_gold": 0.1, "w_ref": 0.0},
            "replay": {"w_teacher": 0.0, "w_gold": 0.0, "w_ref": 1.0},
            "image": {"w_teacher": 0.0, "w_gold": 1.0, "w_ref": 0.5},
        }

        # 1) チャンク境界 (64) を跨ぐ 4 件・異選択肢数・choice/noul・teacher/replay 混在の厳密一致
        batch_vs_seq = {}
        for ckpt in (True, False):
            st = build_small_cpu_student(grad_checkpoint=ckpt, skip_text_tokens=args.skip_text_tokens, seed=11)
            items = [
                _make_synth_prep(length=7, seed=1, n_opts=2, typ="noul", kind="replay"),
                _make_synth_prep(length=19, seed=2, n_opts=4, typ="choice", kind="teacher"),
                _make_synth_prep(length=64, seed=3, n_opts=5, typ="choice", kind="teacher"),
                _make_synth_prep(length=73, seed=4, n_opts=3, typ="choice", kind="replay"),
            ]

            holder = {}

            def seq_loss_fn():
                p = holder["prep"]
                z = st.label_logits(p, use_vision_cache=True)
                return distill_loss(z, p, **holder["w"])[0]

            vg_seq = nn.value_and_grad(st.model, seq_loss_fn)

            seq_logits, seq_losses, seq_grads = [], [], None
            for kind, prep in items:
                holder["prep"], holder["w"] = prep, weights[kind]
                z = st.label_logits(prep, use_vision_cache=True)
                loss, g = vg_seq()
                mx.eval(z, loss, g)
                seq_logits.append([float(x) for x in z.tolist()])
                seq_losses.append(float(loss.item()))
                seq_grads = g if seq_grads is None else tree_map(lambda a, b: a + b, seq_grads, g)
                mx.eval(seq_grads)

            cfg = TextBatchConfig(batch_size=4, max_tokens=256, max_padded_tokens=1024, max_pad_ratio=0.0)
            runner = TextBatchRunner(st, cfg)
            z_list, _meta_b, used_ckpt = batch_label_logits(st, [p for _k, p in items])
            mx.eval(*z_list)
            batch_logits = [[float(x) for x in z.tolist()] for z in z_list]
            batch_losses, batch_grads, meta = runner.value_and_grad(items, weights)

            max_logit_diff = max(
                abs(a - b) for za, zb in zip(seq_logits, batch_logits) for a, b in zip(za, zb)
            )
            max_loss_diff = max(abs(a - b) for a, b in zip(seq_losses, batch_losses))
            total_loss_diff = abs(sum(seq_losses) - sum(batch_losses))
            grad_rel, grad_mad = _grad_diff_stats(
                dict(tree_flatten(seq_grads)),
                dict(tree_flatten(batch_grads)),
            )
            batch_vs_seq[f"grad_checkpoint_{ckpt}"] = {
                "used_checkpoint": used_ckpt,
                "max_logit_abs_diff": max_logit_diff,
                "max_per_item_loss_abs_diff": max_loss_diff,
                "total_loss_abs_diff": total_loss_diff,
                "grad_rel_l2_diff": grad_rel,
                "grad_max_abs_diff": grad_mad,
                "meta": meta,
            }
            assert max_logit_diff < 1e-4, max_logit_diff
            assert max_loss_diff < 1e-4, max_loss_diff
            assert grad_rel < 1e-4, grad_rel

        # 2) 混在ステップ（短文 + 長文 + 画像 + skipped_long）と正規化・AdamW 更新後一致
        st_seq = build_small_cpu_student(grad_checkpoint=True, seed=29)
        st_bat = build_small_cpu_student(grad_checkpoint=True, seed=29)
        step_stream = [
            _make_synth_prep(length=12, seed=10, n_opts=4, typ="choice", kind="teacher"),
            _make_synth_prep(length=62, seed=11, n_opts=4, typ="choice", kind="teacher"),  # 長文（> 48）
            _make_synth_prep(length=28, seed=12, n_opts=2, typ="choice", kind="image", with_image=True),
            _make_synth_prep(length=15, seed=13, n_opts=2, typ="noul", kind="replay"),
            _make_synth_prep(length=33, seed=14, n_opts=5, typ="choice", kind="teacher"),
            _make_synth_prep(length=18, seed=15, n_opts=4, typ="choice", kind="replay"),
            _make_synth_prep(length=24, seed=16, n_opts=2, typ="choice", kind="image", with_image=True),
            _make_synth_prep(length=21, seed=17, n_opts=4, typ="choice", kind="teacher"),
        ]
        tb_cfg = TextBatchConfig(batch_size=4, max_tokens=48, max_padded_tokens=160, max_pad_ratio=1.5)
        singles, packed = partition_step_items(step_stream, tb_cfg)
        assert len(singles) == 3  # 長文 1 + 画像 2

        def run_full_step(st, use_batch: bool):
            holder = {}

            def single_loss():
                p = holder["prep"]
                z = st.label_logits(p, use_vision_cache=True)
                return distill_loss(z, p, **holder["w"])[0]

            vg_single = nn.value_and_grad(st.model, single_loss)
            runner = TextBatchRunner(st, tb_cfg) if use_batch else None
            grads = None
            losses = []
            short_buf = []

            def run_one(k, p):
                nonlocal grads
                if p.get("pixel_values") is not None:
                    p = dict(p, frozen_image_features=st._image_features(p))
                holder["prep"], holder["w"] = p, weights[k]
                loss, g = vg_single()
                mx.eval(loss, g)
                grads = g if grads is None else tree_map(lambda a, b: a + b, grads, g)
                mx.eval(grads)
                losses.append(float(loss.item()))

            for k, p in step_stream:
                if runner is not None and tb_cfg.is_eligible(p):
                    short_buf.append((k, p))
                else:
                    run_one(k, p)

            if short_buf:
                for mb in pack_short_text_batches(short_buf, tb_cfg):
                    if len(mb) == 1:
                        runner.record_singleton(mb[0][1]["n_tokens"])
                        run_one(mb[0][0], mb[0][1])
                    else:
                        ls, g, _m = runner.value_and_grad(mb, weights)
                        grads = g if grads is None else tree_map(lambda a, b: a + b, grads, g)
                        mx.eval(grads)
                        losses.extend(ls)

            grads = tree_map(lambda x: x / len(step_stream), grads)
            grads, gnorm = optim.clip_grad_norm(grads, 1.0)
            opt = optim.AdamW(learning_rate=1e-3, weight_decay=0.0)
            opt.update(st.model, grads)
            mx.eval(st.model.trainable_parameters(), opt.state, gnorm)
            return {
                "mean_loss": sum(losses) / len(losses),
                "grad_norm": float(gnorm.item()),
                "grads": dict(tree_flatten(grads)),
                "params": dict(tree_flatten(st.model.trainable_parameters())),
                "stats": runner.flush_stats() if runner is not None else None,
            }

        res_seq = run_full_step(st_seq, use_batch=False)
        res_bat = run_full_step(st_bat, use_batch=True)
        step_grad_rel, step_grad_mad = _grad_diff_stats(res_seq["grads"], res_bat["grads"])
        param_rel, param_mad = _grad_diff_stats(res_seq["params"], res_bat["params"])
        mixed_step = {
            "singles_count": len(singles),
            "packed_sizes": [len(b) for b in packed],
            "mean_loss_abs_diff": abs(res_seq["mean_loss"] - res_bat["mean_loss"]),
            "grad_norm_abs_diff": abs(res_seq["grad_norm"] - res_bat["grad_norm"]),
            "grad_rel_l2_diff": step_grad_rel,
            "grad_max_abs_diff": step_grad_mad,
            "updated_param_rel_l2_diff": param_rel,
            "updated_param_max_abs_diff": param_mad,
            "text_batch_stats": res_bat["stats"],
        }
        assert mixed_step["mean_loss_abs_diff"] < 1e-4
        assert step_grad_rel < 1e-4
        assert param_mad < 1e-4

        # 3) 境界条件: L=[1, 1], L=[1, 17], L=[16, 16, 16]（パディングなし）
        boundary = {}
        st_b = build_small_cpu_student(grad_checkpoint=True, seed=41)
        for label, lengths in (("len_1_1", (1, 1)), ("len_1_17", (1, 17)), ("equal_16", (16, 16, 16))):
            items_b = [_make_synth_prep(length=L, seed=50 + i, n_opts=4, kind="teacher") for i, L in enumerate(lengths)]
            h_b = {}

            def seq_fn_b():
                p = h_b["prep"]
                return distill_loss(st_b.label_logits(p), p, **h_b["w"])[0]

            vg_b = nn.value_and_grad(st_b.model, seq_fn_b)
            g_s, l_s = None, []
            for k, p in items_b:
                h_b["prep"], h_b["w"] = p, weights[k]
                lo, g = vg_b()
                mx.eval(lo, g)
                l_s.append(float(lo.item()))
                g_s = g if g_s is None else tree_map(lambda a, b: a + b, g_s, g)
                mx.eval(g_s)

            runner_b = TextBatchRunner(st_b, TextBatchConfig(batch_size=4, max_tokens=256, max_padded_tokens=0, max_pad_ratio=0.0))
            l_b, g_b, meta_b = runner_b.value_and_grad(items_b, weights)
            rel_b, mad_b = _grad_diff_stats(dict(tree_flatten(g_s)), dict(tree_flatten(g_b)))
            boundary[label] = {
                "has_padding": meta_b["has_padding"],
                "max_loss_abs_diff": max(abs(a - b) for a, b in zip(l_s, l_b)),
                "grad_rel_l2_diff": rel_b,
                "grad_max_abs_diff": mad_b,
            }
            assert boundary[label]["max_loss_abs_diff"] < 1e-4
            assert rel_b < 1e-4

        return {
            "mode": "cpu",
            "device": str(mx.default_device()),
            "metal_kernel_calls": metal_calls,
            "batch_vs_seq": batch_vs_seq,
            "mixed_step": mixed_step,
            "boundary": boundary,
            "passed": True,
        }
    finally:
        mx.fast.metal_kernel = orig_metal_kernel
        for attr, orig_val in orig_gd_kernels.items():
            setattr(_gd, attr, orig_val)
        mx.set_default_device(prev_dev)


def run_gpu_check(args) -> dict:
    """後日 v3-s4 完了後に GPU で実測するための A/B 比較手順。"""
    import random

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map, tree_unflatten

    from jevdistill import h2o_select
    from jevdistill.grouping import split_training
    from jevdistill.h2o_student import H2OStudent, distill_loss, resolve as resolve_path
    from jevdistill.h2o_select import file_sha256
    from jevdistill.memory import FootprintMeter
    from jevdistill.text_batch import TextBatchConfig, TextBatchRunner, pack_short_text_batches

    mx.set_cache_limit(int(args.cache_limit_gb * (1 << 30)))

    lic = json.load(open(os.path.join(ROOT, "licenses.json"), encoding="utf-8"))["sources"]
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "v2", "train.jsonl"), encoding="utf-8") if l.strip()]
    rows = [r for r in rows if (lic.get(r.get("source")) or {}).get("tier") == "ok"]
    screens = [json.loads(l) for l in open(os.path.join(ROOT, "data", "screens-v3", "train.jsonl"), encoding="utf-8") if l.strip()]
    dev_screens = [json.loads(l) for l in open(os.path.join(ROOT, "data", "screens-v3", "dev.jsonl"), encoding="utf-8") if l.strip()]
    hold_screens = [json.loads(l) for l in open(os.path.join(ROOT, "data", "screens-v3", "eval.jsonl"), encoding="utf-8") if l.strip()]
    holdout = []
    for name in ("val.jsonl", "val_kl.jsonl"):
        p = os.path.join(ROOT, "data", "v2", name)
        if os.path.exists(p):
            holdout += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    sources = set(s.strip() for s in args.sources.split(",") if s.strip()) if args.sources else None
    sp = split_training(
        rows,
        screens,
        dev_text_n=200,
        replay_n=1500,
        dev_image_pairs=40,
        seed=args.seed,
        sources=sources,
        holdout=holdout,
        image_key=lambda r: tuple(file_sha256(resolve_path(p)) for p in r["images"]),
        dev_screens=dev_screens,
        holdout_screens=hold_screens,
    )
    teacher, _held, _stats = h2o_select.filter_teacher(sp["teacher"], 0.7)
    replay = [dict(r, ref=[1.0 / len(r["options"])] * len(r["options"])) for r in sp["replay"]]
    image = [dict(r, ref=[1.0 / len(r["gold"])] * len(r["gold"])) for r in sp["image"]]

    mix = {"teacher": 0.6, "replay": 0.2, "image": 0.2}
    pools = {"teacher": teacher, "replay": replay, "image": image}
    kinds, probs = list(mix), [mix[k] for k in mix]
    order = {k: list(range(len(pools[k]))) for k in kinds}
    for k in kinds:
        random.Random(f"{args.seed}-{k}").shuffle(order[k])

    def draw(step, j):
        r = random.Random(f"{args.seed}-{step}-{j}")
        k = r.choices(kinds, probs)[0]
        idx = r.randrange(len(pools[k]))
        return k, pools[k][order[k][idx]]

    st = H2OStudent()
    st.add_lora(rank=16, scale=2.0)
    mx.random.seed(args.seed)
    upd = [
        (k, mx.random.normal(v.shape, scale=0.02).astype(v.dtype))
        for k, v in tree_flatten(st.model.trainable_parameters())
        if "lora_b" in k or k.endswith(".B")
    ]
    st.model.update(tree_unflatten(upd))
    st.grad_checkpoint = True
    st.grad_checkpoint_skip_text_tokens = args.skip_text_tokens
    st.model.train()
    mx.eval(st.model.trainable_parameters())

    total_steps = args.warmup_steps + args.steps
    prepared_steps: list[list[tuple[str, dict]]] = []
    for step in range(1, total_steps + 1):
        step_items = []
        j = 0
        while len(step_items) < args.grad_accum and j < args.grad_accum * 4:
            kind, row = draw(step, j)
            j += 1
            prep = st.prepare(row)
            limit = 1700 if row.get("images") else 1024
            if prep["n_tokens"] > limit:
                continue
            if prep.get("pixel_values") is not None:
                prep["frozen_image_features"] = st._image_features(prep)
            step_items.append((kind, prep))
        prepared_steps.append(step_items)

    weights = {
        "teacher": {"w_teacher": 1.0, "w_gold": 0.1, "w_ref": 0.0},
        "replay": {"w_teacher": 0.0, "w_gold": 0.0, "w_ref": 1.0},
        "image": {"w_teacher": 0.0, "w_gold": 1.0, "w_ref": 0.5},
    }
    holder = {}

    def loss_fn():
        p = holder["prep"]
        z = st.label_logits(p, use_vision_cache=True)
        return distill_loss(z, p, **holder["w"])[0]

    vg = nn.value_and_grad(st.model, loss_fn)

    def measure_variant(cfg: TextBatchConfig):
        runner = TextBatchRunner(st, cfg) if cfg.enabled else None
        mx.clear_cache()
        mx.reset_peak_memory()
        meter = FootprintMeter().start()
        timed_s = 0.0
        first_measured_loss = None
        first_measured_grads = None
        step_losses = []
        aborted = None

        for step_idx, step_items in enumerate(prepared_steps):
            t0 = time.perf_counter()
            grads = None
            losses = []
            short_buf = []
            for kind, prep in step_items:
                if runner is not None and cfg.is_eligible(prep):
                    short_buf.append((kind, prep))
                else:
                    holder["prep"], holder["w"] = prep, weights[kind]
                    lo, g = vg()
                    mx.eval(lo, g)
                    grads = g if grads is None else tree_map(lambda a, b: a + b, grads, g)
                    mx.eval(grads)
                    del g
                    losses.append(float(lo.item()))
            if short_buf:
                for mb in pack_short_text_batches(short_buf, cfg):
                    if len(mb) == 1:
                        kind, prep = mb[0]
                        runner.record_singleton(prep["n_tokens"])
                        holder["prep"], holder["w"] = prep, weights[kind]
                        lo, g = vg()
                        mx.eval(lo, g)
                        grads = g if grads is None else tree_map(lambda a, b: a + b, grads, g)
                        mx.eval(grads)
                        del g
                        losses.append(float(lo.item()))
                    else:
                        ls, g, _m = runner.value_and_grad(mb, weights)
                        grads = g if grads is None else tree_map(lambda a, b: a + b, grads, g)
                        mx.eval(grads)
                        del g
                        losses.extend(ls)
            grads = tree_map(lambda x: x / len(step_items), grads)
            mx.eval(grads)
            dt = time.perf_counter() - t0
            mean_lv = sum(losses) / len(losses)
            if step_idx >= args.warmup_steps:
                timed_s += dt
                step_losses.append(mean_lv)
                if first_measured_grads is None:
                    first_measured_loss = mean_lv
                    first_measured_grads = dict(tree_flatten(grads))
            del grads
            peak_gb = mx.get_peak_memory() / 1e9
            if peak_gb > args.abort_gb:
                aborted = f"MLX peak {peak_gb:.2f}GB > abort_gb {args.abort_gb}"
                break

        mem = meter.stop()
        return {
            "batch_size": cfg.batch_size,
            "steps_measured": len(step_losses),
            "s_per_step": round(timed_s / max(len(step_losses), 1), 3),
            "total_measured_s": round(timed_s, 3),
            "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 2),
            "footprint_gb": mem.get("phys_footprint_peak_gb"),
            "text_batch": runner.flush_stats() if runner is not None else None,
            "aborted": aborted,
            "_first_loss": first_measured_loss,
            "_first_grads": first_measured_grads,
        }

    base_cfg = TextBatchConfig(batch_size=1)
    base = measure_variant(base_cfg)
    base_loss = base.pop("_first_loss")
    base_grads = base.pop("_first_grads")

    candidates = []
    aborted_reason = base.get("aborted")
    for bs in [int(x) for x in args.batch_sizes.split(",") if x.strip()]:
        if aborted_reason:
            candidates.append({"batch_size": bs, "skipped": aborted_reason})
            continue
        cfg = TextBatchConfig(
            batch_size=bs,
            max_tokens=args.max_tokens,
            max_padded_tokens=args.max_padded_tokens,
            max_pad_ratio=args.max_pad_ratio,
        )
        cand = measure_variant(cfg)
        cand_loss = cand.pop("_first_loss")
        cand_grads = cand.pop("_first_grads")
        if base_grads is not None and cand_grads is not None:
            rel, mad = _grad_diff_stats(base_grads, cand_grads)
            cand["loss_abs_diff"] = abs(cand_loss - base_loss)
            cand["grad_rel_l2_diff"] = rel
            cand["grad_max_abs_diff"] = mad
            cand["speedup"] = round(base["s_per_step"] / max(cand["s_per_step"], 1e-9), 3)
        del cand_grads
        candidates.append(cand)
        if cand.get("aborted") or cand["mlx_peak_gb"] > args.abort_gb:
            aborted_reason = cand.get("aborted") or f"MLX peak {cand['mlx_peak_gb']}GB > {args.abort_gb}GB"

    del base_grads
    return {
        "mode": "gpu",
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "grad_accum": args.grad_accum,
        "max_tokens": args.max_tokens,
        "max_padded_tokens": args.max_padded_tokens,
        "max_pad_ratio": args.max_pad_ratio,
        "skip_text_tokens": args.skip_text_tokens,
        "baseline": base,
        "candidates": candidates,
    }


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()

    if args.mode == "gpu" and not args.allow_concurrent:
        pids = _running_training_pids()
        if pids:
            sys.exit(f"train_h2o_student.py が稼働中（PID={pids}）のため GPU 競合を避けて中止。完了後に実行する")

    if args.mode == "cpu":
        res = run_cpu_check(args)
        out_path = args.out
    else:
        res = run_gpu_check(args)
        out_path = args.out or os.path.join(ROOT, "results", "h2o-text-batch-ab.json")

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("保存:", out_path)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
