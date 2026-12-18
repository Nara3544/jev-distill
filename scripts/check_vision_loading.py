"""CLI for inspecting, CPU-mock verifying, and real-machine benchmarking of Measures 3 & 5.

Modes:
  inspect : Read-only config.json + safetensors header check (never loads weights or uses GPU).
  mock    : CPU-only tiny synthetic qwen3_5 verification across all 4 (lazy x q8) states,
            unload/reload, cache isolation, and error recovery.
  bench   : Real-machine startup / text / first-image / reuse / unload-reload / accuracy-parity CLI.
            Supports isolated subprocess comparison via --compare-modes.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _default_model_dir() -> str:
    return str(ROOT / "models" / "h2o-lightning-4b-8bit")


def build_synthetic_qwen35_checkpoint(
    out_dir: str | Path,
    *,
    dtype: str = "bfloat16",
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_layers: int = 4,
    vision_depth: int = 2,
    vocab_size: int = 128,
) -> dict[str, Any]:
    """Create a tiny self-contained local qwen3_5 checkpoint for CPU mock verification."""
    import mlx.core as mx
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from mlx_vlm.models.qwen3_5.config import ModelConfig, TextConfig, VisionConfig
    from mlx_vlm.models.qwen3_5.qwen3_5 import Model as Qwen35Model
    from mlx.utils import tree_flatten

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Ensure deterministic tiny weights
    mx.random.seed(42)

    special = [
        "<unk>",
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    labels = ["A", "B", "C", "D"]
    words = [
        "Answer:",
        "record:",
        "question:",
        "options:",
        "Which?",
        "hello",
        "world",
        "left",
        "right",
        "red",
        "blue",
        "button",
        "check",
        "state",
    ]
    vocab: dict[str, int] = {}
    for tok in special + labels + words:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    while len(vocab) < vocab_size:
        vocab[f"tok_{len(vocab)}"] = len(vocab)

    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        eos_token="<|endoftext|>",
        unk_token="<unk>",
        additional_special_tokens=[
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
        ],
    )
    fast_tok.save_pretrained(out_path / "tokenizer")
    fast_tok.save_pretrained(out_path)

    (out_path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Qwen3VLProcessor",
                "image_processor_type": "Qwen3VLImageProcessor",
                "size": {"shortest_edge": 256, "longest_edge": 16384},
                "patch_size": 4,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_path / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Qwen3VLProcessor",
                "image_processor": {
                    "image_processor_type": "Qwen3VLImageProcessor",
                    "min_pixels": 256,
                    "max_pixels": 16384,
                    "patch_size": 4,
                    "temporal_patch_size": 2,
                    "merge_size": 2,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    layer_types = [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
        for i in range(num_layers)
    ]
    raw_cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "eos_token_id": vocab["<|endoftext|>"],
        "image_token_id": vocab["<|image_pad|>"],
        "video_token_id": vocab["<|video_pad|>"],
        "vision_start_token_id": vocab["<|vision_start|>"],
        "vision_end_token_id": vocab["<|vision_end|>"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": hidden_size // 4,
            "linear_value_head_dim": hidden_size // 4,
            "linear_conv_kernel_dim": 4,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": hidden_size // 4,
            "rms_norm_eps": 1e-6,
            "vocab_size": vocab_size,
            "max_position_embeddings": 512,
            "full_attention_interval": 4,
            "layer_types": layer_types,
            "partial_rotary_factor": 0.25,
            "tie_word_embeddings": True,
            "rope_parameters": {
                "type": "default",
                "mrope_section": [1, 1, 2],
                "rope_theta": 100000,
                "partial_rotary_factor": 0.25,
            },
        },
        "vision_config": {
            "model_type": "qwen3_5",
            "depth": vision_depth,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": hidden_size,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
    }

    model_cfg = ModelConfig.from_dict(raw_cfg)
    model = Qwen35Model(model_cfg)
    target_dtype = mx.bfloat16 if dtype == "bfloat16" else mx.float32
    model.set_dtype(target_dtype)
    # Keep A_log in float32 like real Qwen3.5 checkpoints
    for k, v in tree_flatten(model.parameters()):
        if k.endswith("A_log"):
            pass
    mx.eval(model.parameters())
    weights = {k: v for k, v in tree_flatten(model.parameters())}
    for k in list(weights):
        if k.endswith("A_log"):
            weights[k] = weights[k].astype(mx.float32)

    weight_file = out_path / "model.safetensors"
    mx.save_safetensors(str(weight_file), weights, metadata={"format": "mlx"})
    (out_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(v.nbytes for v in weights.values())},
                "weight_map": {k: "model.safetensors" for k in sorted(weights)},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_path / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    # Minimal shim & serve_config matching H2OPrompt's contract
    serve_cfg = {
        "temperature": {"choice": 0.75, "noul": 0.8, "score": 0.65},
        "prompt": {"state_compact": True},
        "labels": labels,
        "image": {"max_images": 4, "max_pixels": 16384, "temperature": 1.0},
    }
    (out_path / "serve_config.json").write_text(json.dumps(serve_cfg, indent=2), encoding="utf-8")
    (out_path / "h2o_lightning_shim.py").write_text(
        '''"""Minimal local test shim matching H2OPrompt Contract API."""
VISION_SLOT = "<|vision_start|><|image_pad|><|vision_end|>"


def render_state(state, state_compact=True):
    if isinstance(state, str):
        return state
    if isinstance(state, dict):
        return " ".join(f"{k} {v}" for k, v in sorted(state.items()))
    return str(state)


class Contract:
    def __init__(self, cfg, env=None):
        self.temperature_by_type = dict(cfg["temperature"])
        self.image_temperature = float(cfg["image"]["temperature"])
        self.state_compact = bool(cfg["prompt"]["state_compact"])
        self.labels = list(cfg["labels"])

    def question_prompt(self, state_text, q):
        crit = q.get("criteria") or {}
        if isinstance(crit, dict):
            names = list(crit.keys())
            descs = [str(crit[k]) for k in names]
        else:
            names = [str(i) for i in range(len(crit))]
            descs = [str(x) for x in crit]
        if q.get("type") == "noul" and not names:
            names = ["true", "false"]
            descs = ["true", "false"]
        labels = self.labels[: len(names)]
        instr = q.get("instructions") or "Which?"
        text = f"record: {state_text} question: {instr} options: " + " ".join(labels) + " Answer:"
        return text, names, descs, labels

    def image_prompt(self, state_text, q, images):
        text, names, descs, labels = self.question_prompt(state_text, q)
        slots = " ".join([VISION_SLOT] * len(images))
        return [], f"{slots} {text}", names, descs, labels
''',
        encoding="utf-8",
    )

    from PIL import Image, ImageDraw

    img_a = out_path / "img_left.png"
    img_b = out_path / "img_right.png"
    for path, left in ((img_a, True), (img_b, False)):
        im = Image.new("RGB", (16, 16), (240, 240, 240))
        d = ImageDraw.Draw(im)
        d.rectangle((2 if left else 9, 4, 6 if left else 13, 12), fill=(220, 30, 30))
        im.save(path)

    return {
        "model_dir": str(out_path),
        "images": [str(img_a), str(img_b)],
        "text_rows": [
            {
                "id": "mock_txt_1",
                "type": "choice",
                "state": "state hello",
                "question": "Which?",
                "options": ["left", "right"],
                "gold": [1.0, 0.0],
            },
            {
                "id": "mock_txt_2",
                "type": "choice",
                "state": "state world",
                "question": "Which?",
                "options": ["left", "right"],
                "gold": [0.0, 1.0],
            },
        ],
        "image_rows": [
            {
                "id": "mock_img_1a",
                "pair_id": "pair_1",
                "type": "choice",
                "state": "state check",
                "question": "Which?",
                "options": ["left", "right"],
                "images": [str(img_a)],
                "gold": [1.0, 0.0],
            },
            {
                "id": "mock_img_1b",
                "pair_id": "pair_1",
                "type": "choice",
                "state": "state check",
                "question": "Which?",
                "options": ["left", "right"],
                "images": [str(img_b)],
                "gold": [0.0, 1.0],
            },
        ],
    }


def cmd_inspect(args: argparse.Namespace) -> int:
    from jevdistill.vision_loading import inspect_checkpoint_summary

    summary = inspect_checkpoint_summary(args.model, group_size=args.group_size)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary.get("supported") else 2


def _max_abs_diff(a: list[float], b: list[float]) -> float:
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def cmd_mock(args: argparse.Namespace) -> int:
    import mlx.core as mx
    import mlx.nn as nn
    from jevdistill import h2o_prompt
    from jevdistill.memory import FootprintMeter
    from jevdistill.vision_loading import create_h2o_student, inspect_checkpoint_summary

    mx.set_default_device(mx.cpu)
    tmp_ctx = tempfile.TemporaryDirectory()
    try:
        model_info = build_synthetic_qwen35_checkpoint(tmp_ctx.name)
        model_dir = model_info["model_dir"]
        inspect_res = inspect_checkpoint_summary(model_dir)

        disk_dir = Path(tmp_ctx.name) / "disk_cache"
        modes = [
            ("eager_bf16", False, False),
            ("lazy_bf16", True, False),
            ("eager_q8", False, True),
            ("lazy_q8", True, True),
        ]

        results: dict[str, Any] = {
            "device": str(mx.default_device()),
            "inspect": inspect_res,
            "modes": {},
        }

        for name, lazy_v, q8_v in modes:
            h2o_prompt._SHIM = None
            meter = FootprintMeter().start()
            st = create_h2o_student(
                model_dir,
                lazy_vision=lazy_v,
                quantize_vision_8bit=q8_v,
                disk_cache_dir=str(disk_dir),
                disk_cache_bytes=32 << 20,
                cache_labels=True,
                mlx_cache_limit_bytes=None,
            )
            st.set_disk_cache_enabled(True)
            startup_status = st.vision_status()

            text_preps = [st.prepare(r) for r in model_info["text_rows"]]
            text_probs = [st.predict(p) for p in text_preps]
            after_text_status = st.vision_status()

            img_preps = [st.prepare(r) for r in model_info["image_rows"]]
            t_img0 = time.perf_counter()
            first_img_prob = st.predict(img_preps[0], use_vision_cache=False)
            first_img_ms = (time.perf_counter() - t_img0) * 1000.0
            after_first_img_status = st.vision_status()

            # Reuse same image with vision cache enabled (miss then hit)
            uncached_reuse_prob = st.predict(img_preps[0], use_vision_cache=False)
            cached_miss_prob = st.predict(img_preps[0], use_vision_cache=True)
            cached_hit_prob = st.predict(img_preps[0], use_vision_cache=True)
            second_img_prob = st.predict(img_preps[1], use_vision_cache=True)
            cache_stats = st._vision_cache.stats()
            disk_stats = st._vision_disk_cache.stats() if st._vision_disk_cache else None

            # Verify linear-only quantization when q8_v=True
            vt = st.model.vision_tower
            vt_types = {
                "quantized_linear": sum(
                    1 for _, m in vt.named_modules() if isinstance(m, nn.QuantizedLinear)
                ),
                "linear": sum(
                    1 for _, m in vt.named_modules() if isinstance(m, nn.Linear)
                ),
                "conv3d_quantized": isinstance(vt.patch_embed.proj, nn.QuantizedLinear),
                "embedding_quantized": isinstance(vt.pos_embed, nn.QuantizedEmbedding),
            }

            # Unload -> text -> reload check
            unloaded = st.unload_vision()
            after_unload_status = st.vision_status()
            post_unload_text = st.predict(text_preps[0])
            reloaded_img_prob = st.predict(img_preps[0], use_vision_cache=False)
            after_reload_status = st.vision_status()
            fp = meter.stop()

            results["modes"][name] = {
                "startup_vision_loaded": startup_status["vision_loaded"],
                "after_text_vision_loaded": after_text_status["vision_loaded"],
                "after_first_img_vision_loaded": after_first_img_status["vision_loaded"],
                "after_unload_vision_loaded": after_unload_status["vision_loaded"],
                "after_reload_vision_loaded": after_reload_status["vision_loaded"],
                "unloaded_ok": unloaded,
                "vision_load_count": after_reload_status["vision_load_count"],
                "vision_unload_count": after_reload_status["vision_unload_count"],
                "vision_param_bytes": after_first_img_status["vision_param_bytes"],
                "vt_types": vt_types,
                "first_img_ms": round(first_img_ms, 3),
                "text_probs": text_probs,
                "img_probs": [first_img_prob, second_img_prob],
                "post_unload_text_max_diff": _max_abs_diff(text_probs[0], post_unload_text),
                "reload_img_max_diff": _max_abs_diff(first_img_prob, reloaded_img_prob),
                "cache_vs_uncached_diff": _max_abs_diff(uncached_reuse_prob, cached_hit_prob),
                "cached_miss_vs_hit_diff": _max_abs_diff(cached_miss_prob, cached_hit_prob),
                "cache_stats": cache_stats,
                "disk_stats": disk_stats,
                "vision_fp": st.vision_fingerprint(),
                "footprint": fp,
            }

        # Parity & cache isolation checks
        eager_bf16 = results["modes"]["eager_bf16"]
        lazy_bf16 = results["modes"]["lazy_bf16"]
        eager_q8 = results["modes"]["eager_q8"]
        lazy_q8 = results["modes"]["lazy_q8"]
        results["comparisons"] = {
            "lazy_vs_eager_bf16_text_max_abs_dp": max(
                _max_abs_diff(a, b) for a, b in zip(eager_bf16["text_probs"], lazy_bf16["text_probs"])
            ),
            "lazy_vs_eager_bf16_img_max_abs_dp": max(
                _max_abs_diff(a, b) for a, b in zip(eager_bf16["img_probs"], lazy_bf16["img_probs"])
            ),
            "lazy_vs_eager_q8_img_max_abs_dp": max(
                _max_abs_diff(a, b) for a, b in zip(eager_q8["img_probs"], lazy_q8["img_probs"])
            ),
            "bf16_vs_q8_img_max_abs_dp": max(
                _max_abs_diff(a, b) for a, b in zip(eager_bf16["img_probs"], eager_q8["img_probs"])
            ),
            "bf16_vs_q8_distinct_vision_fp": (
                eager_bf16["vision_fp"] != eager_q8["vision_fp"]
            ),
        }

        # Error recovery check on CPU synthetic model
        h2o_prompt._SHIM = None
        st_err = create_h2o_student(model_dir, lazy_vision=True, quantize_vision_8bit=False, mlx_cache_limit_bytes=None)
        sf_path = Path(model_dir) / "model.safetensors"
        orig_bytes = sf_path.read_bytes()
        # Corrupt the end of safetensors (where vision/weights reside) so vision load fails
        sf_path.write_bytes(orig_bytes[:64])
        err_caught = None
        try:
            st_err.ensure_vision_loaded()
        except Exception as exc:  # noqa: BLE001
            err_caught = f"{type(exc).__name__}: {exc}"
        post_err_status = st_err.vision_status()
        post_err_text_prob = st_err.predict(st_err.prepare(model_info["text_rows"][0]))
        # Restore file and verify recovery
        sf_path.write_bytes(orig_bytes)
        recovered_prob = st_err.predict(st_err.prepare(model_info["image_rows"][0]))
        post_recover_status = st_err.vision_status()
        results["error_recovery"] = {
            "error_caught": err_caught,
            "vision_loaded_after_error": post_err_status["vision_loaded"],
            "vision_load_failures": post_err_status["vision_load_failures"],
            "text_still_worked": len(post_err_text_prob) == 2,
            "recovered_vision_loaded": post_recover_status["vision_loaded"],
            "recovered_img_prob": recovered_prob,
        }

        out_text = json.dumps(results, ensure_ascii=False, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(out_text, encoding="utf-8")
        print(out_text)
        return 0
    finally:
        if not args.keep_temp:
            tmp_ctx.cleanup()
        else:
            print(f"# kept temp dir: {tmp_ctx.name}", file=sys.stderr)


def _load_jsonl(path: str, limit: int = 0) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit > 0 and len(rows) >= limit:
                    break
    return rows


def _default_bench_rows(model_dir: str, image_path: str | None) -> tuple[list[dict], list[dict]]:
    text_rows = [
        {
            "id": "bench_txt_1",
            "type": "choice",
            "state": "task: Classify the request",
            "question": "Is this a billing or login issue?",
            "options": ["billing", "login"],
        },
        {
            "id": "bench_txt_2",
            "type": "noul",
            "state": "status: ok latency_ms: 12",
            "question": "Is the service degraded?",
            "options": ["true", "false"],
        },
    ]
    if image_path is None:
        candidate = Path(model_dir) / "example_receipt.png"
        if candidate.is_file():
            image_path = str(candidate)
    image_rows = []
    if image_path:
        image_rows.append(
            {
                "id": "bench_img_1",
                "type": "choice",
                "state": "task: Inspect the attached image",
                "question": "Which option best describes the main item?",
                "options": ["receipt or document", "blank background"],
                "images": [image_path],
            }
        )
    return text_rows, image_rows


def _run_single_bench(args: argparse.Namespace) -> dict[str, Any]:
    import mlx.core as mx
    from jevdistill import h2o_eval
    from jevdistill.memory import FootprintMeter
    from jevdistill.vision_loading import create_h2o_student

    if args.cpu:
        mx.set_default_device(mx.cpu)

    text_rows, default_img_rows = _default_bench_rows(args.model, args.image)
    if args.text_jsonl:
        text_rows = _load_jsonl(args.text_jsonl, limit=args.text_limit)
    image_rows = (
        _load_jsonl(args.screens_jsonl, limit=args.image_limit)
        if args.screens_jsonl
        else default_img_rows
    )
    if not image_rows:
        raise ValueError("No image rows available; provide --image or --screens-jsonl.")

    cache_limit = (
        None if args.mlx_cache_limit_mib is None else int(args.mlx_cache_limit_mib) << 20
    )
    meter = FootprintMeter().start()
    t_start = time.perf_counter()
    st = create_h2o_student(
        args.model,
        lazy_vision=args.lazy_vision,
        quantize_vision_8bit=args.quantize_vision_8bit,
        vision_group_size=args.vision_group_size,
        cache_labels=args.cache_labels,
        disk_cache_dir=args.disk_cache_dir,
        disk_cache_bytes=(args.disk_cache_mib << 20) if args.disk_cache_dir else 0,
        mlx_cache_limit_bytes=cache_limit,
    )
    if args.disk_cache_dir:
        st.set_disk_cache_enabled(True)
    startup_wall_s = time.perf_counter() - t_start
    startup_status = st.vision_status()

    # 1) Text phase
    text_recs = []
    t_txt0 = time.perf_counter()
    for row in text_rows:
        rec = h2o_eval.run(st, [row])[0]
        text_recs.append(rec)
    text_total_ms = (time.perf_counter() - t_txt0) * 1000.0
    after_text_status = st.vision_status()

    # 2) First image (triggers lazy vision load if enabled)
    first_row = image_rows[0]
    t_prep0 = time.perf_counter()
    first_prep = st.prepare(first_row)
    first_prep_ms = (time.perf_counter() - t_prep0) * 1000.0
    t_pred0 = time.perf_counter()
    first_prob = st.predict(first_prep, use_vision_cache=args.use_vision_cache)
    first_pred_ms = (time.perf_counter() - t_pred0) * 1000.0
    after_first_img_status = st.vision_status()

    # 3) Reuse phase on the same image (uncached vs cached)
    reuse_uncached_ms = []
    reuse_cached_ms = []
    reuse_uncached_probs = []
    reuse_cached_probs = []
    for _ in range(args.repeat_count):
        t0 = time.perf_counter()
        p_u = st.predict(first_prep, use_vision_cache=False)
        reuse_uncached_ms.append((time.perf_counter() - t0) * 1000.0)
        reuse_uncached_probs.append(p_u)
    for _ in range(args.repeat_count):
        t0 = time.perf_counter()
        p_c = st.predict(first_prep, use_vision_cache=True)
        reuse_cached_ms.append((time.perf_counter() - t0) * 1000.0)
        reuse_cached_probs.append(p_c)

    # 4) Full image evaluation set (if multiple rows)
    image_recs = []
    for row in image_rows:
        rec = h2o_eval.run(st, [row], repeat_cache=args.use_vision_cache)[0]
        image_recs.append(rec)

    # 5) Unload -> post-unload text -> reload
    before_unload_status = st.vision_status()
    did_unload = st.unload_vision()
    after_unload_status = st.vision_status()
    post_unload_text_prob = st.predict(st.prepare(text_rows[0]))
    t_rel0 = time.perf_counter()
    reloaded_img_prob = st.predict(first_prep, use_vision_cache=False)
    reload_img_ms = (time.perf_counter() - t_rel0) * 1000.0
    after_reload_status = st.vision_status()
    fp = meter.stop()

    text_summary = h2o_eval.summarize(text_recs) if any(r["row"].get("gold") is not None for r in text_recs) else None
    image_summary = (
        h2o_eval.summarize_images(image_recs)
        if any(r["row"].get("gold") is not None for r in image_recs)
        else None
    )

    return {
        "mode": args.mode_name,
        "model": args.model,
        "device": str(mx.default_device()),
        "lazy_vision": args.lazy_vision,
        "quantize_vision_8bit": args.quantize_vision_8bit,
        "startup": {
            "wall_seconds": startup_wall_s,
            "load_seconds": st.load_seconds,
            "vision_loaded": startup_status["vision_loaded"],
            "lm_param_bytes": startup_status["lm_param_bytes"],
            "vision_param_bytes": startup_status["vision_param_bytes"],
            "mlx_active_bytes": startup_status["mlx_active_bytes"],
        },
        "text_phase": {
            "count": len(text_recs),
            "total_ms": text_total_ms,
            "latencies_ms": [r["ms"] for r in text_recs],
            "vision_loaded_after": after_text_status["vision_loaded"],
            "summary": text_summary,
            "records": [{"id": r["row"].get("id"), "p": r["p"], "ms": r["ms"]} for r in text_recs],
        },
        "first_image_phase": {
            "id": first_row.get("id"),
            "prepare_ms": first_prep_ms,
            "predict_ms": first_pred_ms,
            "total_ms": first_prep_ms + first_pred_ms,
            "vision_load_seconds": after_first_img_status["vision_last_load_seconds"],
            "vision_loaded_after": after_first_img_status["vision_loaded"],
            "vision_param_bytes": after_first_img_status["vision_param_bytes"],
            "vision_quantized": after_first_img_status["vision_quantized"],
            "vision_quantized_layers": after_first_img_status["vision_quantized_layers"],
            "vision_unquantized_layers": after_first_img_status["vision_unquantized_layers"],
            "p": first_prob,
        },
        "reuse_phase": {
            "repeat_count": args.repeat_count,
            "uncached_ms": reuse_uncached_ms,
            "uncached_p50_ms": statistics.median(reuse_uncached_ms) if reuse_uncached_ms else None,
            "cached_ms": reuse_cached_ms,
            "cached_p50_ms": statistics.median(reuse_cached_ms) if reuse_cached_ms else None,
            "cached_vs_uncached_max_diff": _max_abs_diff(
                reuse_uncached_probs[-1], reuse_cached_probs[-1]
            )
            if reuse_uncached_probs and reuse_cached_probs
            else None,
            "vision_cache_stats": st._vision_cache.stats(),
        },
        "image_eval": {
            "count": len(image_recs),
            "summary": image_summary,
            "records": [{"id": r["row"].get("id"), "p": r["p"], "ms": r["ms"]} for r in image_recs],
        },
        "unload_reload_phase": {
            "before_unload_mlx_active_bytes": before_unload_status["mlx_active_bytes"],
            "did_unload": did_unload,
            "after_unload_vision_loaded": after_unload_status["vision_loaded"],
            "after_unload_vision_param_bytes": after_unload_status["vision_param_bytes"],
            "after_unload_mlx_active_bytes": after_unload_status["mlx_active_bytes"],
            "post_unload_text_max_diff": _max_abs_diff(text_recs[0]["p"], post_unload_text_prob)
            if text_recs
            else None,
            "reload_img_ms": reload_img_ms,
            "reload_img_max_diff": _max_abs_diff(first_prob, reloaded_img_prob),
            "after_reload_vision_loaded": after_reload_status["vision_loaded"],
            "vision_load_count": after_reload_status["vision_load_count"],
            "vision_unload_count": after_reload_status["vision_unload_count"],
        },
        "vision_fp": st.vision_fingerprint(),
        "footprint": fp,
    }


_PRESET_MODES = {
    "eager_bf16": (False, False),
    "lazy_bf16": (True, False),
    "eager_q8": (False, True),
    "lazy_q8": (True, True),
}


def cmd_bench(args: argparse.Namespace) -> int:
    if args.compare_modes:
        modes = [m.strip() for m in args.compare_modes.split(",") if m.strip()]
        for m in modes:
            if m not in _PRESET_MODES:
                raise ValueError(f"Unknown mode {m!r}; choose from {sorted(_PRESET_MODES)}")

        runs: dict[str, Any] = {}
        with tempfile.TemporaryDirectory() as tmpd:
            for m in modes:
                lazy_v, q8_v = _PRESET_MODES[m]
                child_out = os.path.join(tmpd, f"{m}.json")
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "bench",
                    "--model",
                    args.model,
                    "--mode-name",
                    m,
                    "--lazy-vision" if lazy_v else "--no-lazy-vision",
                    "--quantize-vision-8bit" if q8_v else "--no-quantize-vision-8bit",
                    "--vision-group-size",
                    str(args.vision_group_size),
                    "--repeat-count",
                    str(args.repeat_count),
                    "--out",
                    child_out,
                ]
                if args.mlx_cache_limit_mib is not None:
                    cmd += ["--mlx-cache-limit-mib", str(args.mlx_cache_limit_mib)]
                if args.text_jsonl:
                    cmd += ["--text-jsonl", args.text_jsonl, "--text-limit", str(args.text_limit)]
                if args.screens_jsonl:
                    cmd += ["--screens-jsonl", args.screens_jsonl, "--image-limit", str(args.image_limit)]
                if args.image:
                    cmd += ["--image", args.image]
                if args.use_vision_cache:
                    cmd.append("--use-vision-cache")
                if args.cache_labels:
                    cmd.append("--cache-labels")
                if args.cpu:
                    cmd.append("--cpu")
                if args.quiet:
                    cmd.append("--quiet")
                subprocess.run(cmd, check=True)
                runs[m] = json.loads(Path(child_out).read_text(encoding="utf-8"))

        base_name = "eager_bf16" if "eager_bf16" in runs else modes[0]
        base = runs[base_name]
        comparisons = {}
        for m, res in runs.items():
            if m == base_name:
                continue
            txt_dp = max(
                (
                    _max_abs_diff(a["p"], b["p"])
                    for a, b in zip(base["text_phase"]["records"], res["text_phase"]["records"])
                ),
                default=0.0,
            )
            img_dp = max(
                (
                    _max_abs_diff(a["p"], b["p"])
                    for a, b in zip(base["image_eval"]["records"], res["image_eval"]["records"])
                ),
                default=0.0,
            )
            comparisons[f"{m}_vs_{base_name}"] = {
                "text_max_abs_dp": txt_dp,
                "image_max_abs_dp": img_dp,
                "startup_delta_s": res["startup"]["wall_seconds"] - base["startup"]["wall_seconds"],
                "first_img_delta_ms": (
                    res["first_image_phase"]["total_ms"] - base["first_image_phase"]["total_ms"]
                ),
                "reuse_uncached_p50_delta_ms": (
                    (res["reuse_phase"]["uncached_p50_ms"] or 0.0)
                    - (base["reuse_phase"]["uncached_p50_ms"] or 0.0)
                ),
                "vision_param_bytes_delta": (
                    res["first_image_phase"]["vision_param_bytes"]
                    - base["first_image_phase"]["vision_param_bytes"]
                ),
            }
        payload = {"baseline": base_name, "runs": runs, "comparisons": comparisons}
    else:
        payload = _run_single_bench(args)

    out_text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(out_text, encoding="utf-8")
    if not args.quiet:
        print(out_text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect config.json & safetensors headers only (no weight load)")
    p_ins.add_argument("--model", default=_default_model_dir())
    p_ins.add_argument("--group-size", type=int, default=64)

    p_mock = sub.add_parser("mock", help="Run CPU-only tiny synthetic qwen3_5 verification")
    p_mock.add_argument("--out", default=None)
    p_mock.add_argument("--keep-temp", action="store_true")

    p_bench = sub.add_parser(
        "bench",
        help="Real-machine startup / first-image / reuse / unload / accuracy comparison CLI",
    )
    p_bench.add_argument("--model", default=_default_model_dir())
    p_bench.add_argument("--mode-name", default="custom")
    p_bench.add_argument(
        "--compare-modes",
        default=None,
        help="Comma-separated isolated subprocess modes (e.g. eager_bf16,lazy_bf16,eager_q8,lazy_q8)",
    )
    p_bench.add_argument("--lazy-vision", dest="lazy_vision", action="store_true", default=True)
    p_bench.add_argument("--no-lazy-vision", dest="lazy_vision", action="store_false")
    p_bench.add_argument(
        "--quantize-vision-8bit", dest="quantize_vision_8bit", action="store_true", default=False
    )
    p_bench.add_argument("--no-quantize-vision-8bit", dest="quantize_vision_8bit", action="store_false")
    p_bench.add_argument("--vision-group-size", type=int, default=64)
    p_bench.add_argument("--text-jsonl", default=None)
    p_bench.add_argument("--text-limit", type=int, default=20)
    p_bench.add_argument("--screens-jsonl", default=None)
    p_bench.add_argument("--image-limit", type=int, default=20)
    p_bench.add_argument("--image", default=None)
    p_bench.add_argument("--repeat-count", type=int, default=3)
    p_bench.add_argument("--use-vision-cache", action="store_true")
    p_bench.add_argument("--cache-labels", action="store_true")
    p_bench.add_argument("--disk-cache-dir", default=None)
    p_bench.add_argument("--disk-cache-mib", type=int, default=256)
    p_bench.add_argument("--mlx-cache-limit-mib", type=int, default=1024)
    p_bench.add_argument("--cpu", action="store_true", help="Force mx.cpu (for synthetic CPU bench checks)")
    p_bench.add_argument("--out", default=None)
    p_bench.add_argument("--quiet", action="store_true")

    return ap


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "inspect":
        return cmd_inspect(args)
    if args.cmd == "mock":
        return cmd_mock(args)
    if args.cmd == "bench":
        return cmd_bench(args)
    parser.error(f"Unknown command: {args.cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
