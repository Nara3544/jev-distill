#!/usr/bin/env bash
# 学習済み LoRA を元モデルに焼き込み、常駐用に4bit量子化する。
#   bash scripts/export_student.sh Qwen/Qwen3.5-4B runs/student-4b runs/student-4b-q4
set -euo pipefail
BASE="$1"; ADAPTER="$2"; OUT="$3"
FUSED="${ADAPTER}-fused"
mlx_lm.fuse --model "$BASE" --adapter-path "$ADAPTER" --save-path "$FUSED"
mlx_lm.convert --hf-path "$FUSED" --mlx-path "$OUT" -q --q-bits 4 --q-group-size 64
# 温度は焼き込み前のものを引き継ぐ（量子化後に evaluate.py --fit-temperature で合わせ直すのが確実）
if [ -f "$ADAPTER/calibration.json" ]; then cp "$ADAPTER/calibration.json" "$OUT/"; fi
echo "done: $OUT  (fused bf16 は $FUSED。不要なら手で消してよい)"
