"""Inference loader for H2OStudent with independent Measure 3 and Measure 5 toggles.

Implements two independent optimizations from ``runs/architecture-review-gemini/report.md``
without modifying any existing files or base model artifacts, and strictly local-only:

- **Measure 3 (``lazy_vision``)**: Load the language side first without reading or
  materializing ``vision_tower`` weights at startup; load ``vision_tower`` on the
  first image input; support explicit ``unload_vision()`` to release vision weights
  and caches on demand.
- **Measure 5 (``quantize_vision_8bit``)**: Optionally 8-bit affine quantize only the
  linear layers inside ``vision_tower`` (preserving ``PatchEmbed`` Conv3d,
  ``pos_embed`` Embedding, and ``LayerNorm`` weights in their checkpoint dtype).

All unsupported architectures, quantization formats, missing local directories, and
error states are raised explicitly, with atomic recovery so ``vision_tower`` never stays
half-initialized and memory/feature caches never mix BF16 and 8-bit vision features.
"""
from __future__ import annotations

import gc
import glob
import json
import math
import os
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from .h2o_prompt import DEFAULT_MODEL, H2OPrompt
from .h2o_student import H2OStudent

_SUPPORTED_MODEL_TYPES = ("qwen3_5",)
_UNSUPPORTED_QUANT_METHODS = frozenset(
    {"fp8", "nvfp4", "mxfp8", "awq", "gptq", "compressed-tensors", "modelopt"}
)
_SUPPORTED_GROUP_SIZES = frozenset({32, 64, 128})
_MAX_HEADER_BYTES = 64 << 20

_SAFETENSORS_NP_DTYPES: dict[str, tuple[Any, int]] = {
    "BOOL": (np.bool_, 1),
    "U8": (np.uint8, 1),
    "I8": (np.int8, 1),
    "U16": (np.uint16, 2),
    "I16": (np.int16, 2),
    "BF16": (np.uint16, 2),
    "F16": (np.float16, 2),
    "U32": (np.uint32, 4),
    "I32": (np.int32, 4),
    "F32": (np.float32, 4),
    "U64": (np.uint64, 8),
    "I64": (np.int64, 8),
    "F64": (np.float64, 8),
}


class UnsupportedVisionLoadingError(ValueError):
    """Raised explicitly when a checkpoint or configuration is unsupported."""


@dataclass(frozen=True)
class VisionLoadingConfig:
    """Independent toggles for Measure 3 (lazy vision) and Measure 5 (8-bit ViT)."""

    lazy_vision: bool = True
    quantize_vision_8bit: bool = False
    vision_bits: int = 8
    vision_group_size: int = 64
    vision_quant_mode: str = "affine"
    unload_vision_cache: bool = True
    mlx_cache_limit_bytes: int | None = 1 << 30
    local_files_only: bool = True

    def validate(self) -> "VisionLoadingConfig":
        if not self.local_files_only:
            raise UnsupportedVisionLoadingError(
                "Remote loading is prohibited; local_files_only must be True."
            )
        if self.mlx_cache_limit_bytes is not None and self.mlx_cache_limit_bytes < 0:
            raise ValueError("mlx_cache_limit_bytes must be >= 0 or None")
        if self.quantize_vision_8bit:
            if self.vision_bits != 8:
                raise UnsupportedVisionLoadingError(
                    f"Only 8-bit vision linear quantization is supported (got vision_bits={self.vision_bits})."
                )
            if self.vision_quant_mode != "affine":
                raise UnsupportedVisionLoadingError(
                    f"Only 'affine' vision quantization is supported (got vision_quant_mode={self.vision_quant_mode!r})."
                )
            if self.vision_group_size not in _SUPPORTED_GROUP_SIZES:
                raise UnsupportedVisionLoadingError(
                    f"Unsupported vision_group_size={self.vision_group_size}; expected one of {sorted(_SUPPORTED_GROUP_SIZES)}."
                )
        return self


@dataclass(frozen=True)
class TensorLocation:
    shard_path: Path
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]
    data_base: int

    @property
    def nbytes(self) -> int:
        return self.data_offsets[1] - self.data_offsets[0]


@dataclass
class CheckpointPlan:
    model_path: Path
    config: dict[str, Any]
    model_type: str
    shard_paths: tuple[Path, ...]
    language_tensors: dict[str, TensorLocation]
    vision_tensors: dict[str, TensorLocation]
    mtp_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    has_unsanitized_conv1d: bool
    vision_already_quantized: bool

    @property
    def vision_available(self) -> bool:
        return len(self.vision_tensors) > 0

    @property
    def shift_norm_weights(self) -> bool:
        return bool(self.mtp_keys) or self.has_unsanitized_conv1d


def _read_json_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise UnsupportedVisionLoadingError(f"Expected JSON object in {path}")
    return data


def _load_local_config(model_path: Path) -> dict[str, Any]:
    from mlx_vlm.utils import _merge_generation_config

    cfg_path = model_path / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in local directory: {model_path}")
    try:
        config = _read_json_file(cfg_path)
    except json.JSONDecodeError as exc:
        raise UnsupportedVisionLoadingError(f"Invalid JSON in {cfg_path}: {exc}") from exc

    gen_path = model_path / "generation_config.json"
    if gen_path.is_file():
        try:
            gen_cfg = _read_json_file(gen_path)
            _merge_generation_config(config, gen_cfg)
        except (json.JSONDecodeError, UnsupportedVisionLoadingError):
            pass
    return config


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Read only the 8-byte header length and JSON header from a safetensors file."""
    with path.open("rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        if file_size < 8:
            raise ValueError(f"Corrupted safetensors file (size < 8 bytes): {path}")
        raw_len = f.read(8)
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > _MAX_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(
                f"Invalid safetensors header length {header_len} in {path} (file_size={file_size})"
            )
        raw_hdr = f.read(header_len)
        if len(raw_hdr) != header_len:
            raise ValueError(f"Truncated safetensors header in {path}")
    try:
        hdr = json.loads(raw_hdr.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {path}")

    data_base = 8 + header_len
    data_size = file_size - data_base
    for key, info in hdr.items():
        if key == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"Invalid tensor entry {key!r} in {path}")
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if dtype not in _SAFETENSORS_NP_DTYPES:
            raise UnsupportedVisionLoadingError(
                f"Unsupported safetensors dtype {dtype!r} for tensor {key!r} in {path}"
            )
        if not isinstance(shape, list) or any(not isinstance(d, int) or d < 0 for d in shape):
            raise ValueError(f"Invalid shape {shape!r} for tensor {key!r} in {path}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(x, int) for x in offsets)
        ):
            raise ValueError(f"Invalid data_offsets {offsets!r} for tensor {key!r} in {path}")
        start, end = offsets
        if start < 0 or end < start or end > data_size:
            raise ValueError(
                f"Out-of-bounds data_offsets {offsets!r} for tensor {key!r} in {path} (data_size={data_size})"
            )
        _, itemsize = _SAFETENSORS_NP_DTYPES[dtype]
        expected_bytes = math.prod(shape) * itemsize if shape else itemsize
        if end - start != expected_bytes:
            raise ValueError(
                f"Byte size mismatch for {key!r} in {path}: offsets span {end - start} bytes, expected {expected_bytes}"
            )
    return hdr, data_base


def _resolve_shard_paths(model_path: Path) -> tuple[Path, ...]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index_data = _read_json_file(index_path)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {index_path}: {exc}") from exc
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Empty or invalid weight_map in {index_path}")
        shard_names = sorted({str(v) for v in weight_map.values()})
        shards = []
        for name in shard_names:
            sp = model_path / name
            if not sp.is_file():
                raise FileNotFoundError(f"Missing safetensors shard referenced by index: {sp}")
            shards.append(sp)
        return tuple(shards)

    shards = sorted(
        Path(p)
        for p in glob.glob(str(model_path / "*.safetensors"))
        if not p.endswith("consolidated.safetensors")
    )
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in local directory: {model_path}")
    return tuple(shards)


def _validate_vision_quant_plan(plan: CheckpointPlan, vcfg: VisionLoadingConfig) -> None:
    """Validate from header metadata that 8-bit vision quantization is feasible."""
    from mlx_vlm.models.qwen3_5.qwen3_5 import sanitize_key

    if plan.vision_already_quantized:
        ckpt_q = plan.config.get("quantization")
        if not isinstance(ckpt_q, dict):
            raise UnsupportedVisionLoadingError(
                "Checkpoint has quantized vision_tower tensors (.scales) without quantization config."
            )
        bits = ckpt_q.get("bits")
        gs = ckpt_q.get("group_size")
        mode = ckpt_q.get("mode", "affine")
        if bits != vcfg.vision_bits or gs != vcfg.vision_group_size or mode != vcfg.vision_quant_mode:
            raise UnsupportedVisionLoadingError(
                f"Checkpoint vision_tower is already quantized as (bits={bits}, group_size={gs}, mode={mode!r}), "
                f"incompatible with (bits={vcfg.vision_bits}, group_size={vcfg.vision_group_size}, mode={vcfg.vision_quant_mode!r})."
            )
        return

    has_quantizable = False
    for raw_key, loc in plan.vision_tensors.items():
        skey = sanitize_key(raw_key)
        if (
            skey.endswith(".weight")
            and len(loc.shape) == 2
            and not skey.endswith("pos_embed.weight")
            and ".norm" not in skey
            and loc.shape[-1] % vcfg.vision_group_size == 0
        ):
            has_quantizable = True
            break
    if not has_quantizable:
        raise UnsupportedVisionLoadingError(
            f"No quantizable 2D vision linear weights divisible by group_size={vcfg.vision_group_size} in {plan.model_path}."
        )


def _validate_quantization_config(config: dict[str, Any]) -> None:
    for field in ("quantization", "quantization_config"):
        q = config.get(field)
        if q is None and isinstance(config.get("text_config"), dict):
            q = config["text_config"].get(field)
        if q is None:
            continue
        if not isinstance(q, dict):
            raise UnsupportedVisionLoadingError(f"{field} must be a dict, got {type(q).__name__}")
        q_method = q.get("quant_method")
        if q_method in _UNSUPPORTED_QUANT_METHODS:
            raise UnsupportedVisionLoadingError(
                f"Quantization method {q_method!r} is not supported by lazy vision loading."
            )
        if q.get("bits") == 1:
            raise UnsupportedVisionLoadingError("1-bit quantization is not supported by lazy vision loading.")
        for k, v in q.items():
            if isinstance(v, dict) and (v.get("bits") == 1 or v.get("quant_method") in _UNSUPPORTED_QUANT_METHODS):
                raise UnsupportedVisionLoadingError(
                    f"Per-layer quantization {k!r}={v!r} is not supported by lazy vision loading."
                )


def inspect_checkpoint(model_dir: str | os.PathLike[str]) -> CheckpointPlan:
    """Inspect config.json and safetensors headers locally without loading weights."""
    from mlx_vlm.models.qwen3_5.qwen3_5 import sanitize_key
    from mlx_vlm.utils import get_model_type

    model_path = Path(model_dir)
    if not model_path.exists() or not model_path.is_dir():
        raise FileNotFoundError(f"Local model directory does not exist: {model_path}")
    if (model_path / "offload_index.json").exists():
        raise UnsupportedVisionLoadingError(
            f"Offload checkpoints (offload_index.json) are not supported: {model_path}"
        )
    if (model_path / "hf_quant_config.json").exists():
        raise UnsupportedVisionLoadingError(
            f"hf_quant_config.json checkpoints are not supported: {model_path}"
        )

    config = _load_local_config(model_path)
    model_type = get_model_type(config)
    if model_type not in _SUPPORTED_MODEL_TYPES:
        raise UnsupportedVisionLoadingError(
            f"Split/lazy vision loading only supports model_type in {_SUPPORTED_MODEL_TYPES}, got {model_type!r}."
        )
    _validate_quantization_config(config)
    vision_cfg = config.get("vision_config") or {}
    if vision_cfg.get("deepstack_visual_indexes"):
        raise UnsupportedVisionLoadingError(
            f"deepstack_visual_indexes={vision_cfg['deepstack_visual_indexes']!r} is not supported."
        )

    shard_paths = _resolve_shard_paths(model_path)
    tie_word_embeddings = bool((config.get("text_config") or {}).get("tie_word_embeddings", config.get("tie_word_embeddings", False)))

    language_tensors: dict[str, TensorLocation] = {}
    vision_tensors: dict[str, TensorLocation] = {}
    mtp_keys: list[str] = []
    unexpected_keys: list[str] = []
    seen_raw_keys: set[str] = set()
    has_unsanitized_conv1d = False

    for sp in shard_paths:
        hdr, data_base = _read_safetensors_header(sp)
        for raw_key, info in hdr.items():
            if raw_key == "__metadata__":
                continue
            if raw_key in seen_raw_keys:
                raise ValueError(f"Duplicate tensor key {raw_key!r} across safetensors shards")
            seen_raw_keys.add(raw_key)
            if "mtp." in raw_key:
                mtp_keys.append(raw_key)
                continue
            if tie_word_embeddings and raw_key == "lm_head.weight":
                continue

            skey = sanitize_key(raw_key)
            shape = tuple(info["shape"])
            if "conv1d.weight" in skey and shape and shape[-1] != 1:
                has_unsanitized_conv1d = True

            loc = TensorLocation(
                shard_path=sp,
                dtype=info["dtype"],
                shape=shape,
                data_offsets=(info["data_offsets"][0], info["data_offsets"][1]),
                data_base=data_base,
            )
            if skey.startswith("vision_tower."):
                vision_tensors[raw_key] = loc
            elif skey.startswith("language_model."):
                language_tensors[raw_key] = loc
            else:
                unexpected_keys.append(raw_key)

    if not language_tensors:
        raise UnsupportedVisionLoadingError(f"No language_model weights found in {model_path}")

    vision_already_quantized = any(
        sanitize_key(k).endswith(".scales") for k in vision_tensors
    )
    return CheckpointPlan(
        model_path=model_path,
        config=config,
        model_type=model_type,
        shard_paths=shard_paths,
        language_tensors=language_tensors,
        vision_tensors=vision_tensors,
        mtp_keys=tuple(sorted(mtp_keys)),
        unexpected_keys=tuple(sorted(unexpected_keys)),
        has_unsanitized_conv1d=has_unsanitized_conv1d,
        vision_already_quantized=vision_already_quantized,
    )


def inspect_checkpoint_summary(model_dir: str | os.PathLike[str], group_size: int = 64) -> dict[str, Any]:
    """Return a JSON-serializable summary of checkpoint compatibility and tensor breakdown."""
    from mlx_vlm.models.qwen3_5.qwen3_5 import sanitize_key

    try:
        plan = inspect_checkpoint(model_dir)
    except Exception as exc:  # noqa: BLE001
        return {
            "model_dir": str(model_dir),
            "supported": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    lm_bytes = sum(loc.nbytes for loc in plan.language_tensors.values())
    vt_bytes = sum(loc.nbytes for loc in plan.vision_tensors.values())
    vt_dtypes = sorted({loc.dtype for loc in plan.vision_tensors.values()})

    quantizable_linear_bytes = 0
    quantizable_linear_names = []
    non_linear_vision_bytes = 0
    for raw_key, loc in sorted(plan.vision_tensors.items()):
        skey = sanitize_key(raw_key)
        is_linear_weight = (
            skey.endswith(".weight")
            and len(loc.shape) == 2
            and not skey.endswith("pos_embed.weight")
            and ".norm" not in skey
            and loc.shape[-1] % group_size == 0
        )
        if is_linear_weight:
            quantizable_linear_bytes += loc.nbytes
            quantizable_linear_names.append(skey)
        else:
            non_linear_vision_bytes += loc.nbytes

    est_q8_linear_bytes = 0
    for raw_key, loc in plan.vision_tensors.items():
        skey = sanitize_key(raw_key)
        if skey in quantizable_linear_names:
            out_d, in_d = loc.shape
            groups = in_d // group_size
            # uint32 packed 8-bit weights (1 byte/elem) + bf16 scales & biases (2 bytes/group each)
            est_q8_linear_bytes += out_d * in_d + out_d * groups * 4

    return {
        "model_dir": str(plan.model_path),
        "supported": True,
        "model_type": plan.model_type,
        "shards": [p.name for p in plan.shard_paths],
        "language_tensor_count": len(plan.language_tensors),
        "language_bytes": lm_bytes,
        "vision_available": plan.vision_available,
        "vision_tensor_count": len(plan.vision_tensors),
        "vision_bytes": vt_bytes,
        "vision_dtypes": vt_dtypes,
        "vision_already_quantized": plan.vision_already_quantized,
        "vision_quantizable_linear_count": len(quantizable_linear_names),
        "vision_quantizable_linear_bytes": quantizable_linear_bytes,
        "vision_non_linear_bytes": non_linear_vision_bytes,
        "estimated_vision_q8_bytes": (
            vt_bytes if plan.vision_already_quantized else non_linear_vision_bytes + est_q8_linear_bytes
        ),
        "unexpected_keys": list(plan.unexpected_keys),
    }


def _load_selected_tensors(tensor_map: dict[str, TensorLocation]) -> dict[str, mx.array]:
    """Read only the specified tensor byte slices from safetensors files (strictly read-only)."""
    by_shard: dict[Path, list[tuple[str, TensorLocation]]] = {}
    for key, loc in tensor_map.items():
        by_shard.setdefault(loc.shard_path, []).append((key, loc))

    loaded: dict[str, mx.array] = {}
    for shard_path, items in by_shard.items():
        items.sort(key=lambda kv: kv[1].data_offsets[0])
        with shard_path.open("rb") as f:
            for key, loc in items:
                start, end = loc.data_offsets
                f.seek(loc.data_base + start)
                raw = f.read(end - start)
                if len(raw) != end - start:
                    raise OSError(f"Short read for tensor {key!r} in {shard_path}")
                np_dtype, _ = _SAFETENSORS_NP_DTYPES[loc.dtype]
                np_arr = np.frombuffer(raw, dtype=np_dtype).reshape(loc.shape)
                arr = mx.array(np_arr)
                if loc.dtype == "BF16":
                    arr = arr.view(mx.bfloat16)
                loaded[key] = arr
    return loaded


def _prepare_model_config(config: dict[str, Any], model_path: Path):
    from mlx_vlm.models.qwen3_5 import Model as Qwen35Model
    from mlx_vlm.models.qwen3_5.config import ModelConfig
    from mlx_vlm.utils import apply_generation_config_defaults, update_module_configs

    cfg = dict(config)
    cfg.setdefault("text_config", cfg.pop("llm_config", {}))
    cfg.setdefault("vision_config", {})
    cfg.setdefault("audio_config", {})
    model_config = ModelConfig.from_dict(cfg)
    model_config = update_module_configs(
        model_config,
        sys.modules[Qwen35Model.__module__.rsplit(".", 1)[0]],
        cfg,
        ["text", "vision"],
    )
    model_config = apply_generation_config_defaults(model_config, cfg)
    if hasattr(model_config, "model_path"):
        model_config.model_path = str(model_path)
    for qk in ("quantization", "quantization_config"):
        qv = getattr(model_config, qk, None)
        if qv is not None:
            cfg[qk] = qv
    return cfg, model_config


def _sanitize_language_weights(
    weights: dict[str, mx.array],
    *,
    shift_norm_weights: bool,
) -> dict[str, mx.array]:
    from mlx_vlm.models.qwen3_5.qwen3_5 import (
        NORM_WEIGHT_SUFFIXES,
        sanitize_key,
        should_offset_norm_weight,
    )

    out: dict[str, mx.array] = {}
    for orig_key, value in weights.items():
        key = sanitize_key(orig_key)
        if "conv1d.weight" in key and value.shape[-1] != 1:
            value = value.moveaxis(2, 1)
        if any(key.endswith(sfx) for sfx in NORM_WEIGHT_SUFFIXES):
            if value.ndim == 1 and should_offset_norm_weight(orig_key, shift_norm_weights):
                value = value + 1.0
        out[key] = value
    return out


def _sanitize_vision_weights(
    weights: dict[str, mx.array],
    vision_config,
) -> dict[str, mx.array]:
    from mlx_vlm.models.qwen3_5.qwen3_5 import sanitize_key
    from mlx_vlm.models.qwen3_5.vision import VisionModel

    prefixed: dict[str, mx.array] = {}
    for orig_key, value in weights.items():
        key = sanitize_key(orig_key)
        if not key.startswith("vision_tower."):
            continue
        subkey = key[len("vision_tower.") :]
        if subkey.endswith("patch_embed.proj.weight") and value.ndim == 5:
            in_ch = vision_config.in_channels
            if value.shape[-1] != in_ch and value.shape[1] == in_ch:
                value = value.transpose(0, 2, 3, 4, 1)
        prefixed[subkey] = value

    return VisionModel(vision_config).sanitize(prefixed)


def _quantize_language_model(
    model: nn.Module,
    config: dict[str, Any],
    lm_weights: dict[str, mx.array],
) -> None:
    from mlx_vlm.quantization.one_bit import _quantization_for_path
    from mlx_vlm.utils import _quantization_for_module_path

    quantization = config.get("quantization")
    if quantization is None:
        return

    def predicate(p: str, m: nn.Module):
        per_module = _quantization_for_module_path(quantization, p, model)
        module_q = per_module if per_module is not None else _quantization_for_path(quantization, p)
        if isinstance(module_q, dict) and module_q.get("bits") == 1:
            return False
        if per_module is not None:
            return per_module
        if not hasattr(m, "to_quantized"):
            return False
        if hasattr(m, "weight") and m.weight.size % 64 != 0:
            return False
        return f"{p}.scales" in lm_weights

    nn.quantize(
        model,
        group_size=quantization["group_size"],
        bits=quantization["bits"],
        mode=quantization.get("mode", "affine"),
        class_predicate=predicate,
    )


def _vision_linear_paths(vt: nn.Module, group_size: int) -> tuple[set[str], list[str]]:
    """Return (quantizable_linear_paths, skipped_linear_paths) inside vision_tower."""
    quantizable: set[str] = set()
    skipped: list[str] = []
    for path, mod in vt.named_modules():
        if isinstance(mod, nn.Linear):
            if hasattr(mod, "weight") and mod.weight.ndim == 2 and mod.weight.shape[-1] % group_size == 0:
                quantizable.add(path)
            else:
                skipped.append(path)
    return quantizable, skipped


def _load_vision_tower_module(
    plan: CheckpointPlan,
    model_config,
    vcfg: VisionLoadingConfig,
) -> tuple[Any, dict[str, Any]]:
    """Load and optionally 8-bit quantize a fresh VisionModel instance."""
    from mlx_vlm.models.qwen3_5.vision import VisionModel
    from mlx_vlm.quantization.one_bit import _quantization_for_path
    from mlx_vlm.utils import _quantization_for_module_path

    if not plan.vision_available:
        raise UnsupportedVisionLoadingError(
            f"Checkpoint has no vision_tower weights: {plan.model_path}"
        )

    raw_weights: dict[str, mx.array] | None = None
    vision_weights: dict[str, mx.array] | None = None
    vt = None
    try:
        raw_weights = _load_selected_tensors(plan.vision_tensors)
        vision_weights = _sanitize_vision_weights(raw_weights, model_config.vision_config)
        del raw_weights
        raw_weights = None

        vt = VisionModel(model_config.vision_config)
        ckpt_quant = plan.config.get("quantization")
        has_scales = any(k.endswith(".scales") for k in vision_weights)

        quantized_layers = 0
        unquantized_layers = 0

        if vcfg.quantize_vision_8bit:
            quantizable_paths, _ = _vision_linear_paths(vt, vcfg.vision_group_size)
            if not quantizable_paths:
                raise UnsupportedVisionLoadingError(
                    "No quantizable nn.Linear layers found in vision_tower for "
                    f"group_size={vcfg.vision_group_size}."
                )
            if has_scales:
                for p in sorted(quantizable_paths):
                    if f"{p}.scales" not in vision_weights:
                        raise UnsupportedVisionLoadingError(
                            f"Checkpoint has partial vision quantization; missing {p}.scales"
                        )
                    qspec = None
                    if isinstance(ckpt_quant, dict):
                        qspec = _quantization_for_module_path(ckpt_quant, f"vision_tower.{p}")
                        if qspec is None:
                            qspec = _quantization_for_path(ckpt_quant, f"vision_tower.{p}")
                    if isinstance(qspec, dict) and qspec:
                        bits = qspec.get("bits", 8)
                        gs = qspec.get("group_size", 64)
                        mode = qspec.get("mode", "affine")
                        if bits != vcfg.vision_bits or gs != vcfg.vision_group_size or mode != vcfg.vision_quant_mode:
                            raise UnsupportedVisionLoadingError(
                                f"Checkpoint vision_tower layer {p!r} is already quantized as "
                                f"(bits={bits}, group_size={gs}, mode={mode!r}), incompatible with "
                                f"(bits={vcfg.vision_bits}, group_size={vcfg.vision_group_size}, mode={vcfg.vision_quant_mode!r})."
                            )
                nn.quantize(
                    vt,
                    group_size=vcfg.vision_group_size,
                    bits=vcfg.vision_bits,
                    mode=vcfg.vision_quant_mode,
                    class_predicate=lambda p, _m: p in quantizable_paths,
                )
            else:
                for p in sorted(quantizable_paths):
                    w_key = f"{p}.weight"
                    if w_key not in vision_weights:
                        raise ValueError(f"Missing expected vision weight {w_key}")
                    w = vision_weights.pop(w_key)
                    wq, scales, *biases = mx.quantize(
                        w,
                        group_size=vcfg.vision_group_size,
                        bits=vcfg.vision_bits,
                        mode=vcfg.vision_quant_mode,
                    )
                    mx.eval(wq, scales, *biases)
                    del w
                    vision_weights[f"{p}.weight"] = wq
                    vision_weights[f"{p}.scales"] = scales
                    if biases:
                        vision_weights[f"{p}.biases"] = biases[0]
                nn.quantize(
                    vt,
                    group_size=vcfg.vision_group_size,
                    bits=vcfg.vision_bits,
                    mode=vcfg.vision_quant_mode,
                    class_predicate=lambda p, _m: p in quantizable_paths,
                )

            vt.load_weights(list(vision_weights.items()), strict=True)
            del vision_weights
            vision_weights = None
            fp_tag = f"vision-loading-v1:q8-g{vcfg.vision_group_size}-{vcfg.vision_quant_mode}"
        else:
            if has_scales:
                if not isinstance(ckpt_quant, dict):
                    raise UnsupportedVisionLoadingError(
                        "Checkpoint vision_tower has quantized tensors (.scales) without quantization config."
                    )

                def ckpt_pred(p: str, m: nn.Module):
                    if f"{p}.scales" not in vision_weights:
                        return False
                    qspec = _quantization_for_module_path(ckpt_quant, f"vision_tower.{p}")
                    if qspec is not None:
                        return qspec
                    return hasattr(m, "to_quantized")

                nn.quantize(
                    vt,
                    group_size=ckpt_quant["group_size"],
                    bits=ckpt_quant["bits"],
                    mode=ckpt_quant.get("mode", "affine"),
                    class_predicate=ckpt_pred,
                )
                fp_tag = (
                    f"vision-loading-v1:ckpt-q{ckpt_quant['bits']}-"
                    f"g{ckpt_quant['group_size']}-{ckpt_quant.get('mode', 'affine')}"
                )
            else:
                fp_tag = "vision-loading-v1:unquantized"

            vt.load_weights(list(vision_weights.items()), strict=True)
            del vision_weights
            vision_weights = None

        for _p, mod in vt.named_modules():
            if isinstance(mod, nn.QuantizedLinear):
                quantized_layers += 1
            elif isinstance(mod, nn.Linear):
                unquantized_layers += 1

        vt._fp_tag = fp_tag
        vt.eval()
        vt.freeze()
        mx.eval(vt.parameters())
        mx.clear_cache()

        meta = {
            "fp_tag": fp_tag,
            "quantized_layers": quantized_layers,
            "unquantized_layers": unquantized_layers,
            "param_bytes": sum(
                v.nbytes for _, v in tree_flatten(vt.parameters()) if isinstance(v, mx.array)
            ),
            "vision_quantized": quantized_layers > 0,
        }
        return vt, meta
    except Exception:
        vt = None
        raw_weights = None
        vision_weights = None
        gc.collect()
        mx.clear_cache()
        raise


def _load_local_processor_and_tokenizer(model_path: Path):
    from transformers import AutoProcessor, AutoTokenizer

    # Ensure qwen3_5 AutoProcessor patch is registered before loading locally.
    import mlx_vlm.models.qwen3_5  # noqa: F401
    from mlx_vlm.utils import load_image_processor, load_processor

    eos_token_id = None
    cfg = _load_local_config(model_path)
    eos_token_id = cfg.get("eos_token_id")

    old_byte = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        image_processor = load_image_processor(model_path, local_files_only=True)
        try:
            processor = load_processor(
                model_path, True, eos_token_ids=eos_token_id, local_files_only=True
            )
        except Exception:
            processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        if image_processor is not None:
            processor.image_processor = image_processor
        tok_dir = model_path / "tokenizer"
        tok_path = tok_dir if tok_dir.is_dir() else model_path
        tokenizer = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
        if hasattr(processor, "tokenizer"):
            processor.tokenizer = tokenizer
    finally:
        sys.dont_write_bytecode = old_byte
    return processor, tokenizer


def _make_lazy_qwen35_model(model_config):
    from mlx_vlm.models.qwen3_5.language import LanguageModel
    from mlx_vlm.models.qwen3_5.qwen3_5 import Model as Qwen35Model

    class _LazyQwen35Model(Qwen35Model):
        def __init__(self, cfg):
            nn.Module.__init__(self)
            self.config = cfg
            self.vision_tower = None
            self.language_model = LanguageModel(cfg.text_config, cfg)
            self._ensure_vision_callback = None

        def get_input_embeddings(
            self,
            input_ids=None,
            pixel_values=None,
            **kwargs,
        ):
            has_visual = pixel_values is not None or kwargs.get("pixel_values_videos") is not None
            if has_visual and self.vision_tower is None:
                cb = getattr(self, "_ensure_vision_callback", None)
                if callable(cb):
                    cb()
                if self.vision_tower is None:
                    raise RuntimeError("vision_tower is not loaded")
            return super().get_input_embeddings(
                input_ids=input_ids,
                pixel_values=pixel_values,
                **kwargs,
            )

    return _LazyQwen35Model(model_config)


class LazyVisionH2OStudent(H2OStudent):
    """H2OStudent inference wrapper with independent Measure 3 (lazy) and Measure 5 (ViT 8-bit)."""

    def __init__(
        self,
        model_dir: str = DEFAULT_MODEL,
        config: VisionLoadingConfig | None = None,
        *,
        cache_labels: bool = False,
        vision_cache_count: int = 256,
        vision_cache_bytes: int = 256 << 20,
        disk_cache_dir: str | None = None,
        disk_cache_bytes: int = 0,
        disk_cache_count: int = 2048,
        adapter_dir: str | None = None,
    ):
        vcfg = (config or VisionLoadingConfig()).validate()
        self.vision_loading_config = vcfg
        self._vision_lock = threading.RLock()
        self._vision_load_count = 0
        self._vision_unload_count = 0
        self._vision_load_failures = 0
        self._vision_last_error: str | None = None
        self._vision_last_load_seconds: float | None = None
        self._vision_total_load_seconds = 0.0
        self._vision_meta: dict[str, Any] = {
            "fp_tag": None,
            "quantized_layers": 0,
            "unquantized_layers": 0,
            "param_bytes": 0,
            "vision_quantized": False,
        }

        if vcfg.mlx_cache_limit_bytes is not None:
            mx.set_cache_limit(int(vcfg.mlx_cache_limit_bytes))

        t0 = time.perf_counter()
        plan = inspect_checkpoint(model_dir)
        if not vcfg.lazy_vision and not plan.vision_available:
            raise UnsupportedVisionLoadingError(
                f"lazy_vision=False requires vision_tower weights, but none exist in {plan.model_path}"
            )
        if vcfg.quantize_vision_8bit and plan.vision_available:
            _validate_vision_quant_plan(plan, vcfg)

        self._checkpoint_plan = plan
        self.model_dir = str(plan.model_path)
        self.prompt = H2OPrompt(self.model_dir)

        cfg, model_config = _prepare_model_config(plan.config, plan.model_path)
        self._model_config = model_config

        lm_raw: dict[str, mx.array] | None = None
        lm_weights: dict[str, mx.array] | None = None
        try:
            lm_raw = _load_selected_tensors(plan.language_tensors)
            lm_weights = _sanitize_language_weights(
                lm_raw, shift_norm_weights=plan.shift_norm_weights
            )
            del lm_raw
            lm_raw = None

            model = _make_lazy_qwen35_model(model_config)
            _quantize_language_model(model, cfg, lm_weights)
            model.load_weights(list(lm_weights.items()), strict=True)
            del lm_weights
            lm_weights = None
            mx.eval(model.language_model.parameters())
            mx.clear_cache()
        except Exception:
            lm_raw = None
            lm_weights = None
            gc.collect()
            mx.clear_cache()
            raise

        self.model = model
        self.model._ensure_vision_callback = self.ensure_vision_loaded
        self.processor, self.tokenizer = _load_local_processor_and_tokenizer(plan.model_path)

        self.lm = self.model.language_model
        self.embed = self.lm.model.embed_tokens
        self.label_ids = self.prompt.label_token_ids(self.encode)
        im = self.prompt.cfg.get("image", {})
        self.max_pixels = int(im.get("max_pixels", 1638400))
        ip = self.processor.image_processor
        self.min_pixels = int(
            getattr(ip, "min_pixels", None)
            or (getattr(ip, "size", None) or {}).get("shortest_edge", 65536)
        )

        self.lora_config = None
        self.configure_cache(vision_cache_count, vision_cache_bytes)
        self.profile = None
        self.cache_labels = bool(cache_labels)
        self._label_weights = None
        self._labels = {}
        self.grad_checkpoint = False
        self.grad_checkpoint_skip_text_tokens = 0
        self._vision_disk_cache = None
        self._vision_disk_enabled = False
        self._vision_fp_cache = None
        self._processor_fp_entry = None
        if disk_cache_dir and disk_cache_bytes > 0 and disk_cache_count > 0:
            self.configure_disk_cache(
                disk_cache_dir, max_bytes=disk_cache_bytes, max_count=disk_cache_count
            )

        self._lm_param_bytes = sum(
            v.nbytes for _, v in tree_flatten(self.lm.parameters()) if isinstance(v, mx.array)
        )
        self.model.eval()
        if adapter_dir:
            if not os.path.isdir(adapter_dir):
                raise FileNotFoundError(f"Local adapter directory does not exist: {adapter_dir}")
            self.load_adapters(adapter_dir)

        if not vcfg.lazy_vision:
            self.ensure_vision_loaded()

        self.load_seconds = time.perf_counter() - t0

    @property
    def lazy_vision(self) -> bool:
        return self.vision_loading_config.lazy_vision

    @property
    def quantize_vision_8bit(self) -> bool:
        return self.vision_loading_config.quantize_vision_8bit

    @property
    def vision_loaded(self) -> bool:
        return self.model.vision_tower is not None

    @property
    def vision_quantized(self) -> bool:
        return bool(self._vision_meta.get("vision_quantized", False))

    def ensure_vision_loaded(self):
        """Load (and optionally 8-bit quantize) vision_tower atomically if not currently loaded."""
        with self._vision_lock:
            if self.model.vision_tower is not None:
                return self.model.vision_tower
            t0 = time.perf_counter()
            try:
                vt, meta = _load_vision_tower_module(
                    self._checkpoint_plan,
                    self._model_config,
                    self.vision_loading_config,
                )
            except Exception as exc:
                self._vision_load_failures += 1
                self._vision_last_error = f"{type(exc).__name__}: {exc}"
                self.model.vision_tower = None
                self._vision_fp_cache = None
                raise
            dt = time.perf_counter() - t0
            self.model.vision_tower = vt
            self._vision_fp_cache = None
            self._vision_meta = meta
            self._vision_load_count += 1
            self._vision_last_load_seconds = dt
            self._vision_total_load_seconds += dt
            self._vision_last_error = None
            return vt

    def unload_vision(
        self,
        *,
        clear_vision_cache: bool | None = None,
        clear_mlx_cache: bool = True,
    ) -> bool:
        """Release vision_tower weights (and optionally feature cache) while keeping LM intact."""
        with self._vision_lock:
            was_loaded = self.model.vision_tower is not None
            self.model.vision_tower = None
            self._vision_fp_cache = None
            self._vision_meta = {
                "fp_tag": None,
                "quantized_layers": 0,
                "unquantized_layers": 0,
                "param_bytes": 0,
                "vision_quantized": False,
            }
            if clear_vision_cache is None:
                clear_vision_cache = self.vision_loading_config.unload_vision_cache
            if clear_vision_cache and getattr(self, "_vision_cache", None) is not None:
                self._vision_cache.clear()
            if was_loaded:
                self._vision_unload_count += 1
            gc.collect()
            if clear_mlx_cache:
                mx.clear_cache()
            return was_loaded

    def clear_all_caches(self, *, clear_mlx_cache: bool = True) -> None:
        """Clear in-memory vision feature cache, label row cache, and vision fingerprint cache."""
        with self._vision_lock:
            if getattr(self, "_vision_cache", None) is not None:
                self._vision_cache.clear()
            self._labels.clear()
            self._vision_fp_cache = None
            gc.collect()
            if clear_mlx_cache:
                mx.clear_cache()

    def vision_fingerprint(self) -> tuple[str, str]:
        with self._vision_lock:
            self.ensure_vision_loaded()
            return super().vision_fingerprint()

    def _image_features(self, prep):
        self.ensure_vision_loaded()
        return super()._image_features(prep)

    def label_logits(self, prep, use_vision_cache=True):
        if prep.get("pixel_values") is not None:
            self.ensure_vision_loaded()
        return super().label_logits(prep, use_vision_cache=use_vision_cache)

    def vision_status(self) -> dict[str, Any]:
        """Return current loading/quantization/memory status without triggering vision load."""
        return {
            "lazy_vision": self.lazy_vision,
            "quantize_vision_8bit": self.quantize_vision_8bit,
            "vision_available": self._checkpoint_plan.vision_available,
            "vision_loaded": self.vision_loaded,
            "vision_quantized": self.vision_quantized,
            "vision_load_count": self._vision_load_count,
            "vision_unload_count": self._vision_unload_count,
            "vision_load_failures": self._vision_load_failures,
            "vision_last_error": self._vision_last_error,
            "vision_last_load_seconds": self._vision_last_load_seconds,
            "vision_total_load_seconds": self._vision_total_load_seconds,
            "vision_quantized_layers": self._vision_meta.get("quantized_layers", 0),
            "vision_unquantized_layers": self._vision_meta.get("unquantized_layers", 0),
            "vision_param_bytes": self._vision_meta.get("param_bytes", 0),
            "vision_fp_tag": self._vision_meta.get("fp_tag"),
            "lm_param_bytes": self._lm_param_bytes,
            "mlx_active_bytes": mx.get_active_memory(),
            "mlx_peak_bytes": mx.get_peak_memory(),
            "mlx_cache_bytes": mx.get_cache_memory(),
            "vision_cache_stats": self._vision_cache.stats(),
        }


def create_h2o_student(
    model_dir: str = DEFAULT_MODEL,
    *,
    lazy_vision: bool = True,
    quantize_vision_8bit: bool = False,
    vision_bits: int = 8,
    vision_group_size: int = 64,
    vision_quant_mode: str = "affine",
    unload_vision_cache: bool = True,
    mlx_cache_limit_bytes: int | None = 1 << 30,
    cache_labels: bool = False,
    vision_cache_count: int = 256,
    vision_cache_bytes: int = 256 << 20,
    disk_cache_dir: str | None = None,
    disk_cache_bytes: int = 0,
    disk_cache_count: int = 2048,
    adapter_dir: str | None = None,
    local_files_only: bool = True,
    config: VisionLoadingConfig | None = None,
) -> LazyVisionH2OStudent:
    """Create an inference-oriented H2OStudent with independent Measure 3 & 5 toggles."""
    if config is None:
        config = VisionLoadingConfig(
            lazy_vision=lazy_vision,
            quantize_vision_8bit=quantize_vision_8bit,
            vision_bits=vision_bits,
            vision_group_size=vision_group_size,
            vision_quant_mode=vision_quant_mode,
            unload_vision_cache=unload_vision_cache,
            mlx_cache_limit_bytes=mlx_cache_limit_bytes,
            local_files_only=local_files_only,
        )
    return LazyVisionH2OStudent(
        model_dir=model_dir,
        config=config,
        cache_labels=cache_labels,
        vision_cache_count=vision_cache_count,
        vision_cache_bytes=vision_cache_bytes,
        disk_cache_dir=disk_cache_dir,
        disk_cache_bytes=disk_cache_bytes,
        disk_cache_count=disk_cache_count,
        adapter_dir=adapter_dir,
    )
