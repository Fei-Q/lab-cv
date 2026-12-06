#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=${BASE:-/mnt/disks/labcv}
PY=${PY:-$BASE/env_qwen_v210_blackwell_cu128/bin/python}
export HF_HOME=${HF_HOME:-$BASE/hf_cache}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$PY" -u train.py "$@"
