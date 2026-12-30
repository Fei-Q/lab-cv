#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-/mnt/disks/labcv/phase4-atomic/ready-v2}"
RUN="${2:-d1}"
if [[ -z "${PYTHON:-}" ]]; then
  KNOWN=/mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python
  if [[ -x "$KNOWN" ]] && "$KNOWN" -c 'import numpy' >/dev/null 2>&1; then PYTHON="$KNOWN"; else PYTHON=python3; fi
fi
if [[ ! -f "$OUT/d1/runs/$RUN/status.json" ]]; then
  echo "Training worker has not reported status yet. Check the launcher log for preparation, CUDA preflight or failure."
  exit 0
fi
exec "$PYTHON" "$DIR/dualdetr/runner.py" monitor --out "$OUT/d1" --run "$RUN"
