#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=${BASE:-/mnt/disks/labcv}
TRAINER=${TRAINER:-$HOME/LabCV_Correction_Training_Run}
PY=${PY:-$BASE/env_qwen_v210_blackwell_cu128/bin/python}
export BASE TRAINER HF_HOME=${HF_HOME:-$BASE/hf_cache}
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
if [[ ${1:-} == monitor ]]; then shift; exec "$PY" -u run_monitor.py --out "$BASE/phase4/runs/p4-correction-v1" "$@"; fi
exec "$PY" -u continue_training.py "$@"
