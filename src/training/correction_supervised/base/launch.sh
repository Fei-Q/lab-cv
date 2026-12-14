#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=${BASE:-/mnt/disks/labcv}
PY=${PY:-$BASE/env_qwen_v210_blackwell_cu128/bin/python}
export BASE HF_HOME=${HF_HOME:-$BASE/hf_cache}
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
if [[ ${1:-} == monitor ]]; then shift; exec "$PY" -u run_monitor.py --out "${RUN:-$BASE/phase4/runs/p4-correction-v1}" "$@"; fi
exec "$PY" -u run_training.py "$@"
