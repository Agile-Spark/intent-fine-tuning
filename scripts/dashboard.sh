#!/usr/bin/env bash
# 打开 SwanLab 本地离线看板，默认 http://127.0.0.1:5092
# 用法: scripts/dashboard.sh [日志目录，默认 adapters/swanlog] [-p 端口]
set -euo pipefail
cd "$(dirname "$0")/.."
LOGDIR="${1:-adapters/swanlog}"
[ $# -gt 0 ] && shift
[ -d "$LOGDIR" ] || { echo "找不到日志目录 $LOGDIR，请先用 scripts/train.sh 训练一次"; exit 1; }
exec uv run swanlab watch "$LOGDIR" "$@"
