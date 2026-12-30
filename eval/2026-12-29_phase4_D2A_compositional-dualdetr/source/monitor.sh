#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python}"
OUT="${OUT:-/mnt/disks/labcv/phase4-atomic/d2a-v1}"
for mode in scratch warm; do
  echo "=== D2A $mode ==="
  "$PYTHON" "$DIR/runner.py" monitor --out "$OUT/$mode" --run d2a
done
