#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${PYTHON:-}" ]]; then
  KNOWN=/mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python
  if [[ -x "$KNOWN" ]] && "$KNOWN" -c 'import numpy, torch, scipy' >/dev/null 2>&1; then
    PYTHON="$KNOWN"
  else
    PYTHON=python3
  fi
fi
exec "$PYTHON" -u "$DIR/launch.py" "$@"
