#!/usr/bin/env bash
# 训练并把曲线记录到 SwanLab 本地离线看板 (<adapter_path>/swanlog)，同时保存终端日志到 logs/train.log。
# 用法: scripts/train.sh [额外的 mlx_lm.lora 参数，如 --iters 1000 --learning-rate 5e-5]
set -euo pipefail
cd "$(dirname "$0")/.."
export SWANLAB_MODE="${SWANLAB_MODE:-local}"   # local: 仅本地记录，不上传、不需要登录
mkdir -p logs
uv run mlx_lm.lora --config configs/lora.yaml "$@" 2>&1 | tee logs/train.log
