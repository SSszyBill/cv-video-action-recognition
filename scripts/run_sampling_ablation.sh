#!/usr/bin/env bash
# 帧采样消融：4 种采样策略 x 5 档帧数，每组 3 个随机种子。
# 用法: bash scripts/run_sampling_ablation.sh [骨干名]
set -euo pipefail
cd "$(dirname "$0")/.."
BACKBONE="${1:-clip-vit-b16}"

for sampler in uniform tsn dense motion; do
  for n in 1 2 4 8 16; do
    python -m src.train --backbone "$BACKBONE" --sampler "$sampler" --num-frames "$n" --seeds 0 1 2
  done
done
python -m src.zero_shot --backbone "$BACKBONE" --sampler uniform --num-frames 8
