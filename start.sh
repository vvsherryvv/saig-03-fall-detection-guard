#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export ULTRALYTICS_OFFLINE=1
export YOLO_OFFLINE=1

if [ -x ".venv/bin/uvicorn" ]; then
  UVICORN=".venv/bin/uvicorn"
elif [ -x "../crowd-risk-guard/.venv/bin/uvicorn" ]; then
  UVICORN="../crowd-risk-guard/.venv/bin/uvicorn"
else
  UVICORN="uvicorn"
fi

PORT="${PORT:-8030}"
echo "=========================================================="
echo "  街区晕倒跌倒风险识别与辅助提示平台 (#03 · 本地离线版)"
echo "  访问地址: http://127.0.0.1:${PORT}"
echo "  合规声明: 100%本地离线 | 零人脸识别 | 人工复核提示制"
echo "=========================================================="

exec "${UVICORN}" backend.app.main:app --host 127.0.0.1 --port "${PORT}"
