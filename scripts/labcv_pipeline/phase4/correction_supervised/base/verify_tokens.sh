#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=${BASE:-/mnt/disks/labcv}
PY=${PY:-$BASE/env_qwen_v210_blackwell_cu128/bin/python}
export HF_HOME=${HF_HOME:-$BASE/hf_cache}
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
exec "$PY" -u verify_tokens_vm.py --source-run "$BASE/phase4/runs/p4-v1" --out "${OUT:-$BASE/phase4/correction-data-verification}" "$@"
