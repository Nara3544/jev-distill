"""H2O-Lightning-4B の混合量子化予算（標準ライブラリのみ、重みは読まない）。

python scripts/h2o_quant_budget.py --baseline-mlx-peak 5644330102
python scripts/h2o_quant_budget.py --config models/h2o-lightning-4b-8bit/config.json --plan bits.json

bits.json は {"language_model.model.layers.0.mlp.up_proj": 6} の形。省略は 8bit。
対象は言語側の主要 200 投影のみ。画像塔、共有埋め込み、ゲート a/b 等は不変。
実測のピーク、プロセス常駐量、精度や速度の達成判定には使わない。
"""
import argparse
import json
from pathlib import Path


# H2O / Qwen3.5-4B を想定。ローカル config は --config で別途照合する。
# https://huggingface.co/h2oai/h2o-lightning-4b/blob/main/config.json
# https://github.com/Neywa-Labs/mlx-vlm/blob/v0.7.12/mlx_vlm/models/qwen3_5/language.py#L943-L970
# 同 L1097-L1150。full attention の q_proj はゲートを含み、幅が 2 倍。
DIMS = {
    "num_hidden_layers": 32, "hidden_size": 2560, "intermediate_size": 9216,
    "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256,
    "linear_num_key_heads": 16, "linear_key_head_dim": 128,
    "linear_num_value_heads": 32, "linear_value_head_dim": 128,
}
TYPES = (["linear_attention"] * 3 + ["full_attention"]) * 8
BASE = {"bits": 8, "group_size": 64, "mode": "affine"}


def check_config(cfg):
    if not isinstance(cfg, dict) or not isinstance(cfg.get("text_config"), dict):
        raise ValueError("text_config が必要です")
    tc = cfg["text_config"]
    for key, value in DIMS.items():
        if type(tc.get(key)) is not int or tc[key] != value:
            raise ValueError(f"text_config.{key} が想定外です")
    if tc.get("layer_types") != TYPES:
        raise ValueError("layer_types が想定外です")
    for field in ("quantization", "quantization_config"):
        spec = cfg.get(field, BASE if field == "quantization_config" else None)
        if spec != BASE or any(type(spec[k]) is not type(v) for k, v in BASE.items()):
            raise ValueError("元の一律 affine 8bit / group 64 の構成のみ対象です")


def projections():
    """名前 →（投影群、入力幅、出力幅）。LoRA の全層既定キーと同じ範囲。"""
    rows = {}
    h, f = DIMS["hidden_size"], DIMS["intermediate_size"]
    q = DIMS["num_attention_heads"] * DIMS["head_dim"]
    kv = DIMS["num_key_value_heads"] * DIMS["head_dim"]
    k = DIMS["linear_num_key_heads"] * DIMS["linear_key_head_dim"]
    v = DIMS["linear_num_value_heads"] * DIMS["linear_value_head_dim"]
    for i, kind in enumerate(TYPES):
        root = f"language_model.model.layers.{i}."
        rows[root + "mlp.gate_proj"] = ("mlp", h, f)
        rows[root + "mlp.up_proj"] = ("mlp", h, f)
        rows[root + "mlp.down_proj"] = ("mlp", f, h)
        if kind == "linear_attention":
            rows[root + "linear_attn.in_proj_qkv"] = ("delta", h, 2 * k + v)
            rows[root + "linear_attn.in_proj_z"] = ("delta", h, v)
            rows[root + "linear_attn.out_proj"] = ("delta", v, h)
        else:
            rows[root + "self_attn.q_proj"] = ("full", h, 2 * q)
            rows[root + "self_attn.k_proj"] = ("full", h, kv)
            rows[root + "self_attn.v_proj"] = ("full", h, kv)
            rows[root + "self_attn.o_proj"] = ("full", q, h)
    return rows


PROJECTIONS = projections()


def presets():
    for mlp, delta, full in ((8, 8, 8), (6, 8, 8), (4, 8, 8), (6, 6, 6),
                             (4, 4, 8), (4, 4, 6), (4, 4, 4)):
        bits = {"mlp": mlp, "delta": delta, "full": full}
        yield f"mlp{mlp}_delta{delta}_full{full}", {
            name: bits[group] for name, (group, _, _) in PROJECTIONS.items()
        }


def estimate(plan, *, baseline=None, budget=4_000_000_000, rank=0,
             adapter_bytes=4, scale_bytes=2):
    if not isinstance(plan, dict):
        raise ValueError("プランはモジュール名 → bit 数の JSON オブジェクトです")
    for key, bits in plan.items():
        if key not in PROJECTIONS or type(bits) is not int or bits not in (4, 6, 8):
            raise ValueError(f"想定外の対象または bit 数: {key}={bits}")
    if type(rank) is not int or rank < 0 or type(budget) is not int or budget <= 0:
        raise ValueError("rank は非負、budget は正の整数です")
    if any(type(x) is not int or x not in (2, 4) for x in (adapter_bytes, scale_bytes)):
        raise ValueError("要素のバイト数は 2 または 4 です")
    packed = metadata = adapter = 0
    by_group = {"mlp": 0, "delta": 0, "full": 0}
    for key, (group, cols, rows) in PROJECTIONS.items():
        bits = plan.get(key, 8)
        if cols % BASE["group_size"] or (cols * bits) % 32:
            raise ValueError(f"行ごとの uint32 パック不可: {key}")
        count = rows * cols
        packed += rows * (cols * bits // 32) * 4
        metadata += (count // BASE["group_size"]) * 2 * scale_bytes  # scale + bias
        saved = count * (8 - bits) // 8
        by_group[group] += saved
        adapter += (cols + rows) * rank * adapter_bytes
    savings = sum(by_group.values())
    result = {
        "projection_payload_bytes": packed + metadata,
        "projection_savings_bytes": savings,
        "savings_by_group_bytes": by_group,
        "added_all_projection_lora_bytes": adapter,
        "net_static_savings_bytes": savings - adapter,
    }
    if baseline is not None:
        if type(baseline) is not int or baseline < packed + metadata + savings:
            raise ValueError("基準 MLX ピークが想定する 8bit 投影量を下回っています")
        peak = baseline - savings + adapter
        result["if_other_allocations_unchanged"] = {
            "mlx_peak_bytes": peak, "headroom_bytes": budget - peak,
        }
    return result


def read_json(path):
    def unique(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"JSON キーの重複: {key}")
            obj[key] = value
        return obj

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="元の 8bit config.json の構造を照合")
    parser.add_argument("--plan", type=Path, help="個別 bit 指定の JSON。省略時は候補一覧")
    parser.add_argument("--baseline-mlx-peak", type=int, help="追加 LoRA なしの基準 MLX ピーク (B)")
    parser.add_argument("--budget", type=int, default=4_000_000_000, help="比較用予算 (B)")
    parser.add_argument("--rank", type=int, default=0, help="全 200 投影への追加 LoRA。0 はなし")
    parser.add_argument("--adapter-bytes", type=int, choices=(2, 4), default=4)
    parser.add_argument("--scale-bytes", type=int, choices=(2, 4), default=2, help="scale と bias 各要素")
    args = parser.parse_args()
    try:
        if args.config:
            check_config(read_json(args.config))
        plans = [("custom", read_json(args.plan))] if args.plan else presets()
        results = {
            name: estimate(plan, baseline=args.baseline_mlx_peak, budget=args.budget,
                           rank=args.rank, adapter_bytes=args.adapter_bytes,
                           scale_bytes=args.scale_bytes)
            for name, plan in plans
        }
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "scope": "H2O 200 language projections only; not model size, measured peak or process RSS",
        "config_checked": bool(args.config),
        "scale_bytes": args.scale_bytes, "adapter_bytes": args.adapter_bytes, "rank": args.rank,
        "baseline_mlx_peak_bytes": args.baseline_mlx_peak, "budget_bytes": args.budget,
        "estimates": results,
    }, indent=2))


if __name__ == "__main__":
    main()
