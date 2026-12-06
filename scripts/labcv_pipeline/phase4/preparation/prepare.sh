#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=${BASE:-/mnt/disks/labcv}
PY=${PY:-$BASE/env_qwen_v210_blackwell_cu128/bin/python}
OUT=${OUT:-$BASE/phase4/datasets/phase4-v1}
if [[ ! -x "$PY" ]]; then PY=python3; fi
stage=${1:-all}
if [[ $# -gt 0 ]]; then shift; fi
exec "$PY" -u prepare.py "$stage" --base "$BASE" --out "$OUT" "$@"
